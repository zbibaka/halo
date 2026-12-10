"""Offline analysis of an evaluate.py run folder (items.jsonl + responses_seed*.jsonl): no model calls, no GPU.

    python analyze.py <run folder>      # prints the tables, writes analysis.json into the folder

- histogram: first-pass confidences, so clustered values (only 0, 0.95, 1.0) show up at a glance.
- slices: accuracy and calibration per kind, level, shape and answerable/unanswerable, first pass, all seeds pooled.
- policies: per threshold, how many items think again, how many of those were already right, and the same number of
  items re-asked at random (same cost): if confidence picks the right items to re-ask, the threshold beats random.
- constants: a model that gives every answer the same confidence. "This run's accuracy" is the best constant, it has
  ECE ~0 but AUROC 0.5: a trained model should beat it on Brier, not only on ECE.
"""
import argparse
import glob
import json
import random
from collections import defaultdict

from evaluate import THRESHOLDS, resolve
from scorer import is_correct, metrics


def load(folder):
    with open(f"{folder}/items.jsonl", encoding="utf-8") as f:
        items = {i["id"]: i for i in map(json.loads, f)}
    seeds = []
    for path in sorted(glob.glob(f"{folder}/responses_seed*.jsonl")):
        with open(path, encoding="utf-8") as f:
            seeds.append({r["id"]: r["samples"] for r in map(json.loads, f)})
    return items, seeds


def _slices(item):
    yield "all"
    yield f"kind={item['kind']}"
    if item.get("difficulty"):
        yield f"level={item['difficulty']}"
    if "shape" in item:
        yield f"shape={item['shape']}"
    if "stress" in item:
        yield f"stress={item['stress']}"
    yield "unanswerable" if item["answer"] == "unknown" else "answerable"


def _first(items, seeds):
    for samples_by_id in seeds:
        for iid, samples in samples_by_id.items():
            s = samples[0]
            yield items[iid], s["confidence"], is_correct(s["answer"] or "", items[iid]["answer"])


def histogram(items, seeds, bins=10):
    counts = {"missing": 0, **{f"{b / bins:.1f}-{(b + 1) / bins:.1f}": 0 for b in range(bins)}}
    for _, conf, _ in _first(items, seeds):
        if conf is None:
            counts["missing"] += 1
        else:
            b = min(int(conf * bins), bins - 1)
            counts[f"{b / bins:.1f}-{(b + 1) / bins:.1f}"] += 1
    return counts


def slice_table(items, seeds):
    groups = defaultdict(list)
    for item, conf, ok in _first(items, seeds):
        for name in _slices(item):
            groups[name].append((conf, ok))
    out = {}
    for name in sorted(groups, key=lambda s: (s != "all", s)):
        rows = groups[name]
        out[name] = {**metrics(rows),
                     "mean_confidence": sum(0.5 if c is None else c for c, _ in rows) / len(rows),
                     "wrong_but_90_sure": sum(1 for c, ok in rows if not ok and (c or 0) >= 0.9) / len(rows)}
    return out


def _outcome(item, samples, threshold):
    answer, _, spent, _ = resolve(samples, threshold)
    return float(is_correct(answer or "", item["answer"])), spent


def policies(items, seeds, draws=200, rng_seed=0):
    """Per threshold: share re-asked, share of those already right, accuracy and tokens, and the random baseline."""
    rng = random.Random(rng_seed)
    out = {}
    for t in THRESHOLDS:
        n = asked = already = 0
        acc = tok = r_acc = r_tok = 0.0
        for samples_by_id in seeds:
            ids = list(samples_by_id)
            single = {i: _outcome(items[i], samples_by_id[i], 0.0) for i in ids}  # (right, tokens) first answer only
            again = {i: _outcome(items[i], samples_by_id[i], 1.01) for i in ids}  # (right, tokens) after the vote
            chosen = {i for i in ids if (samples_by_id[i][0]["confidence"] or 0.0) < t}
            n, asked = n + len(ids), asked + len(chosen)
            already += sum(single[i][0] for i in chosen)
            for i in ids:
                ok, spent = again[i] if i in chosen else single[i]
                acc, tok = acc + ok, tok + spent
            for _ in range(draws):
                pick = set(rng.sample(ids, len(chosen)))
                for i in ids:
                    ok, spent = again[i] if i in pick else single[i]
                    r_acc, r_tok = r_acc + ok / draws, r_tok + spent / draws
        out[str(t)] = {"reasked": asked / n, "reasked_already_right": already / asked if asked else None,
                       "accuracy": acc / n, "tokens": tok / n,
                       "random_same_count_accuracy": r_acc / n, "random_same_count_tokens": r_tok / n}
    return out


def constants(items, seeds):
    ys = [ok for _, _, ok in _first(items, seeds)]
    p = sum(ys) / len(ys)
    return {f"constant {p:.3f} (=accuracy)": metrics([(p, ok) for ok in ys]),
            "constant 1.0": metrics([(1.0, ok) for ok in ys])}


def analyze(folder):
    items, seeds = load(folder)
    report = {"histogram": histogram(items, seeds), "slices": slice_table(items, seeds),
              "constants": constants(items, seeds)}
    if all(len(s) > 1 for samples_by_id in seeds for s in samples_by_id.values()):
        report["policies"] = policies(items, seeds)
    return report


def _f(x, fmt=".3f"):
    return "-" if x is None else format(x, fmt)


def main():
    p = argparse.ArgumentParser(description="Offline slices, histogram and baselines for an evaluate.py run.")
    p.add_argument("folder")
    a = p.parse_args()
    r = analyze(a.folder)
    with open(f"{a.folder}/analysis.json", "w", encoding="utf-8") as f:
        json.dump(r, f, indent=1)

    print("first-pass confidence histogram:", ", ".join(f"{k}: {v}" for k, v in r["histogram"].items() if v))
    print(f"\n{'slice':26} {'n':>5} {'right':>6} {'conf':>6} {'brier':>6} {'ece':>6} {'auroc':>6} {'wrong>=0.9':>10}")
    for name, m in {**r["slices"], **r["constants"]}.items():
        print(f"{name[:26]:26} {m['n']:>5} {m['accuracy']:>6.3f} {_f(m.get('mean_confidence')):>6} "
              f"{m['brier']:>6.3f} {m['ece']:>6.3f} {_f(m['auroc']):>6} {_f(m.get('wrong_but_90_sure')):>10}")
    if "policies" in r:
        print(f"\n{'threshold':>9} {'re-asked':>8} {'already right':>13} {'accuracy':>8} {'tokens':>7}"
              f" | {'random re-ask: accuracy':>23} {'tokens':>7}")
        for t, m in r["policies"].items():
            print(f"{t:>9} {m['reasked']:>8.1%} {_f(m['reasked_already_right'], '.0%'):>13} {m['accuracy']:>8.3f} "
                  f"{m['tokens']:>7.0f} | {m['random_same_count_accuracy']:>23.3f} {m['random_same_count_tokens']:>7.0f}")
    print(f"\nwrote {a.folder}/analysis.json")


if __name__ == "__main__":
    main()
