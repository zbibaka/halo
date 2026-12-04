"""Train-vs-eval overlap audit: how close each eval item comes to any training item. Standard library only.

Measures, on lowercased words:
  exact             eval questions that appear verbatim in training
  13-gram hit       eval items sharing any 13-word run with a training item (the GPT-3 decontamination test)
  5-gram Jaccard    shared 5-word chunks / all chunks of the pair, max over training items (near-duplicate at 0.8)
--mask_numbers repeats it with every number replaced by one token, which shows how alike the templates are.
"""
import argparse
import json
import re
from collections import Counter, defaultdict

from generator import make_items

_WORD = re.compile(r"[a-z0-9]+")


def shingles(text, n, mask_numbers=False):
    words = _WORD.findall(text.lower())
    if mask_numbers:
        words = ["#" if w.isdigit() else w for w in words]
    return {tuple(words[i:i + n]) for i in range(max(1, len(words) - n + 1))}


def max_similarity(eval_texts, train_texts, n, mask_numbers=False):
    """For each eval text: (best Jaccard of its n-gram set against any train text, index of that train text)."""
    train_sets = [shingles(t, n, mask_numbers) for t in train_texts]
    index = defaultdict(list)
    for j, s in enumerate(train_sets):
        for g in s:
            index[g].append(j)
    best = []
    for text in eval_texts:
        a = shingles(text, n, mask_numbers)
        shared = Counter(j for g in a for j in index.get(g, ()))
        scores = [(k / (len(a) + len(train_sets[j]) - k), j) for j, k in shared.items()]
        best.append(max(scores, default=(0.0, -1)))
    return best


def _load(path, n, seed):
    if path:
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    return make_items(n, seed)


def _summary(items, near, hit13):
    groups = defaultdict(list)
    for item, (jac, _), hit in zip(items, near, hit13):
        for key in ("all", f"kind={item['kind']}", f"difficulty={item['difficulty']}"):
            groups[key].append((jac, hit))
    return {key: {"n": len(rows),
                  "mean_max_jaccard5": round(sum(j for j, _ in rows) / len(rows), 3),
                  "max_jaccard5": round(max(j for j, _ in rows), 3),
                  "share_jaccard5>=0.5": round(sum(j >= 0.5 for j, _ in rows) / len(rows), 3),
                  "share_jaccard5>=0.8": round(sum(j >= 0.8 for j, _ in rows) / len(rows), 3),
                  "share_13gram_hit": round(sum(h for _, h in rows) / len(rows), 3)}
            for key, rows in sorted(groups.items())}


def main():
    p = argparse.ArgumentParser(description="Measure how close eval items come to training items.")
    p.add_argument("--train", help="training items JSONL; default: generate --train_n items from --train_seed")
    p.add_argument("--train_n", type=int, default=4000)
    p.add_argument("--train_seed", type=int, default=1000)
    p.add_argument("--eval", help="eval items JSONL; default: generate --eval_n items from --eval_seed")
    p.add_argument("--eval_n", type=int, default=500)
    p.add_argument("--eval_seed", type=int, default=0)
    p.add_argument("--mask_numbers", action="store_true")
    p.add_argument("--out", help="optional JSON report")
    a = p.parse_args()

    train, evals = _load(a.train, a.train_n, a.train_seed), _load(a.eval, a.eval_n, a.eval_seed)
    train_q, eval_q = [t["question"] for t in train], [e["question"] for e in evals]
    near = max_similarity(eval_q, train_q, 5, a.mask_numbers)
    hit13 = [jac > 0 for jac, _ in max_similarity(eval_q, train_q, 13, a.mask_numbers)]
    report = {"exact_duplicates": len(set(eval_q) & set(train_q)), "mask_numbers": a.mask_numbers,
              "summary": _summary(evals, near, hit13),
              "closest": [{"eval_id": evals[i]["id"], "train_id": train[j]["id"], "jaccard5": round(jac, 3)}
                          for i, (jac, j) in sorted(enumerate(near), key=lambda x: -x[1][0])[:5]]}
    print(json.dumps(report, indent=2))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
