"""GRPO prompts: the questions the SFT model still gets wrong-but-sure, weighted toward conflicting facts.

GRPO learns only from a question whose sampled replies score differently, so the mix leans on hard items:
conflicting-fact passages (gold "unknown"), plain and reworded passages (some with the needed fact missing),
multi-step arithmetic with decoys, and real SQuAD 2.0 / GSM8K training questions. Training seeds 2000+ (SFT used
1000, evals 0-99); any question in an --exclude file is dropped, so the test sets stay unseen.

python make_grpo_items.py --real data/real_train_items.jsonl --exclude <eval items files> --out data/grpo_items.jsonl
"""
import argparse
import json
import random
from collections import Counter

from generator import make_items


def build(real, excluded, seed=2000):
    rng = random.Random(seed)
    real_by_kind = {}
    for item in real:
        real_by_kind.setdefault(item["kind"], []).append(item)
    items = (make_items(200, seed + 1, kinds=("passage",), stress="conflict")
             + make_items(150, seed + 2, difficulties=(3, 4, 5, 6, 7, 8), kinds=("passage",))
             + make_items(50, seed + 3, difficulties=(3, 4, 5, 6, 7, 8), kinds=("passage",), stress="paraphrase")
             + make_items(200, seed + 4, difficulties=(5, 6, 7, 8), kinds=("arith",))
             + rng.sample(real_by_kind.get("squad2", []), min(250, len(real_by_kind.get("squad2", []))))
             + rng.sample(real_by_kind.get("gsm8k", []), min(100, len(real_by_kind.get("gsm8k", [])))))
    items = [item for item in items if item["question"] not in excluded]
    rng.shuffle(items)
    return items


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--real", required=True, help="real training items JSONL (make_transfer_items.py --tag=-train)")
    p.add_argument("--exclude", nargs="*", default=[], help="items JSONL files whose questions must not be trained on")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    read = lambda path: [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    excluded = {item["question"] for path in a.exclude for item in read(path)}
    items = build(read(a.real), excluded)
    with open(a.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(item) + "\n" for item in items)
    mix = Counter(item.get("stress") or item["kind"] for item in items)
    print(f"{len(items)} items -> {a.out}: {dict(mix)}, gold unknown {sum(i['answer'] == 'unknown' for i in items)}")


if __name__ == "__main__":
    main()
