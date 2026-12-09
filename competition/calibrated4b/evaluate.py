"""Score a served model on calibrated4b items: accuracy and calibration, single pass and with think-again.

Standard library only; talks to any OpenAI-compatible endpoint (vLLM, SGLang, OpenRouter).
Every item is sampled 1 + k times, so one run gives the think-again result at every threshold: an item whose first
confidence is below the threshold answers with the confidence-weighted vote of all its samples and pays for all of them.
Threshold 0 is the plain single pass.
"""
import argparse
import json
import os
import random
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor

from generator import make_items
from report_html import write_report
from scorer import SYSTEM_PROMPT, is_correct, metrics, parse, weighted_vote

THRESHOLDS = (0.0, 0.3, 0.5, 0.7, 0.9, 1.01)  # 0 = never think again, 1.01 = always


def progress(seed, done, total, right, elapsed):
    """One status line: bar, items done, right so far on the first answer, time left."""
    bar = "#" * round(24 * done / total)
    left = elapsed / done * (total - done)
    return (f"seed {seed} [{bar:<24}] {done}/{total} questions | {right} right ({right / done:.0%}) | "
            f"{elapsed:.0f}s spent, ~{left:.0f}s left")


def build_client(base_url, model, temperature, max_tokens, timeout):
    """complete(question, seed) -> (reply text, completion tokens). Retries server errors, fails loud on bad requests."""
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if os.environ.get("OPENAI_API_KEY"):  # only for hosted endpoints; the local eval needs no key
        headers["Authorization"] = f"Bearer {os.environ['OPENAI_API_KEY']}"

    def complete(question, seed):
        body = {"model": model, "temperature": temperature, "max_tokens": max_tokens, "seed": seed,
                "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]}
        request = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    out = json.load(response)
                return out["choices"][0]["message"]["content"] or "", out.get("usage", {}).get("completion_tokens", 0)
            except (urllib.error.URLError, TimeoutError) as error:
                client_error = isinstance(error, urllib.error.HTTPError) and error.code < 500 and error.code != 429
                if client_error or attempt == 3:
                    raise
                time.sleep(2 ** attempt)

    return complete


def sample_item(item, seed, complete, k):
    """1 + k samples of one item, each with its own request seed fixed by (seed, item id, sample index)."""
    samples = []
    for j in range(1 + k):
        text, tokens = complete(item["question"], zlib.crc32(f"{seed}/{item['id']}/{j}".encode()))
        answer, confidence = parse(text)
        samples.append({"response": text, "answer": answer, "confidence": confidence, "tokens": tokens})
    return samples


def resolve(samples, threshold):
    """(answer, confidence, tokens spent, thought again?) for one item. A missing first confidence counts as 0."""
    first = samples[0]
    if (first["confidence"] or 0.0) >= threshold:
        return first["answer"], first["confidence"], first["tokens"], False
    answer, share = weighted_vote([(s["answer"], s["confidence"]) for s in samples])
    return answer, share, sum(s["tokens"] for s in samples), True


def score(items, samples_by_id, threshold):
    rows, tokens, rethought = [], 0, 0
    for item in items:
        answer, confidence, spent, again = resolve(samples_by_id[item["id"]], threshold)
        rows.append((confidence, is_correct(answer, item["answer"])))
        tokens += spent
        rethought += again
    return {**metrics(rows), "mean_tokens": tokens / len(items), "think_again_rate": rethought / len(items)}


def per_item(items, samples_by_id, threshold):
    """[(1.0 if right else 0.0, tokens spent)] per item, in item order, for the bootstrap."""
    resolved = [resolve(samples_by_id[item["id"]], threshold) for item in items]
    return [(float(is_correct(r[0], item["answer"])), r[2]) for r, item in zip(resolved, items)]


def bootstrap_ci(runs, base=None, col=0, reps=2000, rng_seed=0):
    """(mean, low, high) 95% interval. Resamples items (not seeds); each item is averaged over seeds first.
    col 0 = accuracy, 1 = tokens. With `base` (runs at another threshold), the interval is for the paired difference."""
    n = len(runs[0])
    vals = [statistics.mean(r[j][col] for r in runs) - (statistics.mean(r[j][col] for r in base) if base else 0)
            for j in range(n)]
    rng = random.Random(rng_seed)
    means = sorted(statistics.fmean(rng.choices(vals, k=n)) for _ in range(reps))
    return statistics.fmean(vals), means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def _mean_and_spread(reports):
    """Mean and sample standard deviation over seeds, per metric, skipping metrics a seed left undefined."""
    out = {}
    for key in reports[0]:
        values = [r[key] for r in reports if r[key] is not None]
        if values:
            out[key] = {"mean": statistics.mean(values), "std": statistics.stdev(values) if len(values) > 1 else 0.0}
    return out


def main():
    p = argparse.ArgumentParser(description="Score a served model: accuracy, calibration, think-again.")
    p.add_argument("--model", required=True, help="served model name")
    p.add_argument("--base_url", default="http://localhost:8000/v1")
    p.add_argument("--items", help="items JSONL from generator.py; default: generate --n items with --item_seed")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--item_seed", type=int, default=0)
    p.add_argument("--seeds", default="0,1,2", help="sampling seeds, one full run each")
    p.add_argument("--k", type=int, default=4, help="extra samples per item for think-again (0 = single pass only)")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max_tokens", type=int, default=2048)
    p.add_argument("--timeout", type=float, default=180)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--dashboard", action="store_true", help="open the live dashboard in the browser (local runs)")
    a = p.parse_args()

    if a.items:
        with open(a.items, encoding="utf-8") as f:
            items = [json.loads(line) for line in f if line.strip()]
    else:
        items = make_items(a.n, a.item_seed)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "items.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(item) + "\n" for item in items)

    complete = build_client(a.base_url, a.model, a.temperature, a.max_tokens, a.timeout)
    thresholds = THRESHOLDS if a.k else (0.0,)
    per_seed, runs = {}, {str(t): [] for t in thresholds}
    seeds, run_start = [int(s) for s in a.seeds.split(",")], time.time()
    # Live files for dashboard.py: one line per answered item, written as it lands.
    with open(os.path.join(a.out, "live_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"model": a.model, "k": a.k, "seeds": seeds, "started": run_start}, f)
    live = open(os.path.join(a.out, "live.jsonl"), "w", encoding="utf-8")
    if a.dashboard:
        from dashboard import serve
        server, url = serve(a.out)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"live dashboard: {url}", file=sys.stderr)
    for seed in seeds:
        all_samples, right, start = [], 0, time.time()
        with ThreadPoolExecutor(a.workers) as pool:
            for item, s in zip(items, pool.map(lambda item: sample_item(item, seed, complete, a.k), items)):
                all_samples.append(s)
                live.write(json.dumps({"seed": seed, "id": item["id"], "t": time.time() - run_start, "samples": s}) + "\n")
                live.flush()
                right += is_correct(s[0]["answer"], item["answer"])
                print(f"\r{progress(seed, len(all_samples), len(items), right, time.time() - start)}",
                      end="", file=sys.stderr, flush=True)
        print(file=sys.stderr)
        samples_by_id = {item["id"]: s for item, s in zip(items, all_samples)}
        # "response" is the first sample, so `scorer.py --responses` re-scores the single pass by kind and difficulty.
        with open(os.path.join(a.out, f"responses_seed{seed}.jsonl"), "w", encoding="utf-8") as f:
            for item, s in zip(items, all_samples):
                f.write(json.dumps({"id": item["id"], "response": s[0]["response"], "samples": s}) + "\n")
        per_seed[seed] = {str(t): score(items, samples_by_id, t) for t in thresholds}
        for t in thresholds:
            runs[str(t)].append(per_item(items, samples_by_id, t))
        print(f"seed {seed}: single-pass accuracy {per_seed[seed]['0.0']['accuracy']:.3f}")

    summary = {str(t): _mean_and_spread([r[str(t)] for r in per_seed.values()]) for t in thresholds}
    # Gain is measured against the single pass; threshold 1.01 (always think again) is the fair "just vote" baseline.
    ci = {str(t): {"accuracy": bootstrap_ci(runs[str(t)]), "tokens": bootstrap_ci(runs[str(t)], col=1),
                   **({"accuracy_gain": bootstrap_ci(runs[str(t)], runs["0.0"])} if t else {})} for t in thresholds}
    report = {"model": a.model, "n_items": len(items), "k": a.k, "temperature": a.temperature,
              "seeds": per_seed, "summary": summary, "ci95": ci}
    with open(os.path.join(a.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n{'threshold':>9} {'accuracy':>15} {'brier':>7} {'ece':>7} {'auroc':>7} {'tokens':>8} {'again':>6}")
    for t in thresholds:
        s = summary[str(t)]
        auroc = f"{s['auroc']['mean']:.3f}" if "auroc" in s else "n/a"
        print(f"{t:>9} {s['accuracy']['mean']:>8.3f} +-{s['accuracy']['std']:.3f} {s['brier']['mean']:>7.3f} "
              f"{s['ece']['mean']:>7.3f} {auroc:>7} {s['mean_tokens']['mean']:>8.0f} {s['think_again_rate']['mean']:>6.2f}")
    print(f"\n95% intervals over {len(items)} items (bootstrap); gain = accuracy minus single pass:")
    for t in thresholds:
        c = ci[str(t)]
        gain = "gain {:+.3f} [{:+.3f}, {:+.3f}]".format(*c["accuracy_gain"]) if "accuracy_gain" in c else "(baseline)"
        print(f"{t:>9} accuracy {c['accuracy'][0]:.3f} [{c['accuracy'][1]:.3f}, {c['accuracy'][2]:.3f}]  {gain}  "
              f"tokens {c['tokens'][0]:.0f} [{c['tokens'][1]:.0f}, {c['tokens'][2]:.0f}]")
    print(f"\ncharts: {write_report([a.out], os.path.join(a.out, 'report.html'))}  (open it in a browser)")
    live.close()
    if a.dashboard:  # keep the page alive to explore the finished run
        print(f"dashboard still open at {url}  (Ctrl+C to close)")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            server.shutdown()


if __name__ == "__main__":
    main()
