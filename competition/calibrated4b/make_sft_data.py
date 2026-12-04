"""Build the SFT safety-net dataset: the base model's own replies, relabelled with honest confidence.

Each training item is sampled --samples times from the served base model. The confidence target is the share of
those samples that are correct, and the row keeps one of the model's own well-formed replies (drawn at random,
right or wrong) with its confidence replaced by that target. The answers stay the model's own, so SFT teaches
calibration only. Training items use seeds 1000+; questions that appear in an --exclude file (the eval) are dropped.
Output rows are Halo SFT rows: {"messages": [system, user, assistant], ...} (conversation_field: messages).
"""
import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor

from evaluate import build_client, sample_item
from generator import make_items
from scorer import SYSTEM_PROMPT, is_correct, is_well_formed, with_confidence


def build_row(item, samples, rng):
    """One SFT row for an item, or None when no sample follows the reply format."""
    target = sum(is_correct(s["answer"], item["answer"]) for s in samples) / len(samples)
    usable = [s for s in samples if is_well_formed(s["response"])]
    if not usable:
        return None
    reply = with_confidence(rng.choice(usable)["response"], target)
    return {
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": item["question"]},
                     {"role": "assistant", "content": reply}],
        "id": item["id"], "kind": item["kind"], "difficulty": item["difficulty"], "confidence_target": target,
    }


def main():
    p = argparse.ArgumentParser(description="Sample the base model and write calibrated SFT rows.")
    p.add_argument("--model", required=True, help="served base model name")
    p.add_argument("--base_url", default="http://localhost:8000/v1")
    p.add_argument("--n", type=int, default=4000)
    p.add_argument("--item_seed", type=int, default=1000, help="training seeds are 1000+, eval seeds 0-99")
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--exclude", nargs="*", default=[], help="items JSONL files whose questions must not be trained on")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max_tokens", type=int, default=2048)
    p.add_argument("--timeout", type=float, default=180)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--out", required=True, help="output JSONL")
    a = p.parse_args()
    if a.item_seed < 1000:
        raise SystemExit("--item_seed must be 1000 or more: seeds 0-99 make the eval items")

    excluded = set()
    for path in a.exclude:
        with open(path, encoding="utf-8") as f:
            excluded.update(json.loads(line)["question"] for line in f if line.strip())
    items = [item for item in make_items(a.n, a.item_seed) if item["question"] not in excluded]

    complete = build_client(a.base_url, a.model, a.temperature, a.max_tokens, a.timeout)
    with ThreadPoolExecutor(a.workers) as pool:
        all_samples = list(pool.map(lambda item: sample_item(item, a.item_seed, complete, a.samples - 1), items))

    rng = random.Random(a.item_seed)
    rows = [build_row(item, samples, rng) for item, samples in zip(items, all_samples)]
    kept = [row for row in rows if row is not None]
    with open(a.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row) + "\n" for row in kept)
    targets = [row["confidence_target"] for row in kept]
    print(f"wrote {len(kept)} rows to {a.out}: {a.n - len(items)} dropped as eval overlap, "
          f"{len(rows) - len(kept)} with no well-formed sample; mean target {sum(targets) / max(1, len(targets)):.3f}")


if __name__ == "__main__":
    main()
