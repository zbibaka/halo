"""Build the SFT dataset from the base model's own replies, relabelled with honest confidence.

Each training item is sampled --samples times from the served base model; the confidence target is the share of
those samples that are correct. The row keeps one of the model's own well-formed replies with its confidence
replaced by that target:
  --keep correct  (default) rejection sampling: a correct reply, so SFT raises accuracy too; items the model
                  never got right are dropped, so no wrong answer is trained on
  --keep any      a reply drawn right or wrong, so SFT teaches calibration only (the ablation)
  --keep calibrate  a correct reply when any sample was right, else a wrong one (round 2: keeps the low targets);
                  with --max_full_share, rows with target 1.0 are cut down to that share of the output
--prior A shrinks each target toward the mean share (as if A more samples hit the mean), so 0/8 and 8/8 stop
being taught as certain 0% and 100% (round-2 v3)
The raw samples are saved beside the output (<out>.samples.jsonl); --from_samples rebuilds rows from them without a
server, so both variants come from one sampling run. Training items use seeds 1000+; questions in an --exclude file
(the eval) are dropped. Output rows are Halo SFT rows: {"messages": [system, user, assistant], ...}.
"""
import argparse
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor

from evaluate import build_client, sample_item
from generator import make_items
from scorer import _CONF, SYSTEM_PROMPT, is_correct, is_well_formed, with_confidence


def build_row(item, samples, rng, keep):
    """One SFT row for an item, or None when no sample qualifies (none well-formed, or none correct under 'correct').

    The target is the item's share of correct samples, by choice: under rejection sampling every kept reply is
    correct, so "is this reply right" would always be 1.0 and teach nothing. The share is the base model's chance of
    being right on this question, a calibrated target; GRPO's Brier reward then scores each reply's own correctness."""
    correct = [is_correct(s["answer"], item["answer"]) for s in samples]
    target = sum(correct) / len(samples)
    formed = [(s, ok) for s, ok in zip(samples, correct) if is_well_formed(s["response"])]
    usable = [s for s, ok in formed if ok or keep == "any"]
    if keep == "calibrate":  # a right reply when there is one, else a wrong one: never-right items teach a low target
        usable = [s for s, ok in formed if ok] or [s for s, _ in formed]
    if not usable:
        return None
    reply = rng.choice(usable)["response"]
    reply = with_confidence(reply[:_CONF.search(reply).end()], target)  # end at the first confidence: models repeat it
    return {  # content before role, as in ultrachat: Halo refuses to mix the two key orders in one run
        "messages": [{"content": SYSTEM_PROMPT, "role": "system"},
                     {"content": item["question"], "role": "user"},
                     {"content": reply, "role": "assistant"}],
        "id": item["id"], "kind": item["kind"], "difficulty": item["difficulty"], "confidence_target": target,
        **({"stress": item["stress"]} if item.get("stress") else {}),
    }


def _sample_items(a):
    """(item, samples) pairs from the served model, saved to <out>.samples.jsonl; also the eval-overlap count."""
    if a.item_seed < 1000:
        raise SystemExit("--item_seed must be 1000 or more: seeds 0-99 make the eval items")
    excluded = set()
    for path in a.exclude:
        with open(path, encoding="utf-8") as f:
            excluded.update(json.loads(line)["question"] for line in f if line.strip())
    extra = []
    for path in a.extra_items:  # real train-split items (make_transfer_items.py --tag=-train), mixed in as they are
        with open(path, encoding="utf-8") as f:
            extra += [json.loads(line) for line in f if line.strip()]
    items = [item for item in make_items(a.n, a.item_seed) + extra if item["question"] not in excluded]
    complete = build_client(a.base_url, a.model, a.temperature, a.max_tokens, a.timeout)
    with ThreadPoolExecutor(a.workers) as pool:
        all_samples = list(pool.map(lambda item: sample_item(item, a.item_seed, complete, a.samples - 1), items))
    with open(os.path.splitext(a.out)[0] + ".samples.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"item": item, "samples": s}) + "\n" for item, s in zip(items, all_samples))
    return list(zip(items, all_samples)), a.n + len(extra) - len(items)


def main():
    p = argparse.ArgumentParser(description="Sample the base model and write calibrated SFT rows.")
    p.add_argument("--model", help="served base model name (not needed with --from_samples)")
    p.add_argument("--base_url", default="http://localhost:8000/v1")
    p.add_argument("--keep", choices=("correct", "any", "calibrate"), default="correct",
                   help="correct: rejection sampling (default); any: calibration-only ablation")
    p.add_argument("--max_full_share", type=float, default=1.0,
                   help="cap the share of target-1.0 rows (0.4 = at most 40%%), dropping random ones")
    p.add_argument("--cap_groups", nargs="*", default=[],
                   help="apply --max_full_share only within these kinds/stress groups (e.g. arith gsm8k); default all")
    p.add_argument("--prior", type=float, default=0,
                   help="shrink each target toward the mean share, as if this many extra samples (e.g. 8); 0 = off")
    p.add_argument("--prior_by_group", action="store_true",
                   help="with --prior: shrink toward each kind/stress group's own mean instead of the overall mean")
    p.add_argument("--from_samples", help="a saved .samples.jsonl to rebuild rows from, instead of sampling")
    p.add_argument("--n", type=int, default=4000)
    p.add_argument("--item_seed", type=int, default=1000, help="training seeds are 1000+, eval seeds 0-99")
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--extra_items", nargs="*", default=[], help="items JSONL files to add to the generated items")
    p.add_argument("--exclude", nargs="*", default=[], help="items JSONL files whose questions must not be trained on")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max_tokens", type=int, default=2048)
    p.add_argument("--timeout", type=float, default=180)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--out", required=True, help="output JSONL")
    a = p.parse_args()

    if a.from_samples:
        with open(a.from_samples, encoding="utf-8") as f:
            pairs = [(r["item"], r["samples"]) for r in (json.loads(line) for line in f if line.strip())]
        overlap = 0  # excluded when the samples were drawn
    elif a.model:
        pairs, overlap = _sample_items(a)
    else:
        p.error("--model is required unless --from_samples is given")

    rng = random.Random(a.item_seed)
    rows = [build_row(item, samples, rng, a.keep) for item, samples in pairs]
    kept = [row for row in rows if row is not None]
    qualified = len(kept)
    group = lambda row: row.get("stress") or row["kind"]
    capped = [row for row in kept if not a.cap_groups or group(row) in a.cap_groups]
    full = [row for row in capped if row["confidence_target"] == 1.0]
    rest = [row for row in capped if row["confidence_target"] < 1.0]
    cap = int(a.max_full_share / (1 - a.max_full_share) * len(rest)) if a.max_full_share < 1 else len(full)
    if len(full) > cap:  # rows outside --cap_groups stay whole, so look-alike items keep their 1.0 examples
        drop = {id(row) for row in rng.sample(full, len(full) - cap)}
        kept = [row for row in kept if id(row) not in drop]
        rng.shuffle(kept)
    if a.prior:  # 0/8 is a noisy estimate, not a true 0%: pull each share toward the mean (empirical-Bayes shrinkage)
        m = sum(row["confidence_target"] for row in kept) / len(kept)
        by_group = {}  # --prior_by_group: each kind (or stress group) pulls toward its own mean (hierarchical prior)
        for row in kept:
            by_group.setdefault(group(row), []).append(row["confidence_target"])
        means = {g: sum(v) / len(v) if a.prior_by_group else m for g, v in by_group.items()}
        if a.prior_by_group:
            print("group means:", {g: round(v, 3) for g, v in sorted(means.items())})
        for row in kept:
            share = row["share_correct"] = row["confidence_target"]
            row["confidence_target"] = (a.samples * share + a.prior * means[group(row)]) / (a.samples + a.prior)
            reply = row["messages"][2]
            reply["content"] = with_confidence(reply["content"], row["confidence_target"])
        print(f"--prior {a.prior}: mean share {m:.3f}, so 0/{a.samples} -> {a.prior * m / (a.samples + a.prior):.2f} "
              f"and {a.samples}/{a.samples} -> {(a.samples + a.prior * m) / (a.samples + a.prior):.2f}")
    with open(a.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row) + "\n" for row in kept)
    targets = [row["confidence_target"] for row in kept]
    tokens = [s["tokens"] for _, samples in pairs for s in samples]
    print(f"wrote {len(kept)} rows to {a.out} (keep={a.keep}): {overlap} dropped as eval overlap, "
          f"{len(rows) - qualified} with no qualifying sample, {qualified - len(kept)} target-1.0 rows cut by "
          f"--max_full_share; mean target {sum(targets) / max(1, len(targets)):.3f}")
    # Check this on a small --n first: replies cut off at --max_tokens grade wrong and drag the targets down.
    print(f"replies: mean {sum(tokens) / max(1, len(tokens)):.0f} tokens, longest {max(tokens, default=0)}, "
          f"{sum(t >= a.max_tokens for t in tokens)} of {len(tokens)} reached --max_tokens {a.max_tokens}")


if __name__ == "__main__":
    main()
