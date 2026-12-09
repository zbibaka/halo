"""Real-question transfer set: does calibration learned on our made-up items hold on real questions?

One real twin per generated kind, in the same item format, so `evaluate.py --items` scores them unchanged:
  squad2  SQuAD 2.0 dev (CC BY-SA 4.0): a Wikipedia passage and a question; about half have no answer in the
          passage, and their answer is "unknown". Twin of our passage items.
  gsm8k   GSM8K test (MIT): grade-school word problems with a number answer. Twin of our arith items.
The dev/test parts are never trained on. The train parts (train-v2.0.json, GSM8K train.jsonl) can be converted the
same way with `--tag=-train` (with the "=") and mixed into SFT data with `make_sft_data.py --extra_items`. Standard library only.

Download the two files first (about 4.4 MB and 0.7 MB):
  https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json
  https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
python make_transfer_items.py --squad dev-v2.0.json --gsm8k test.jsonl --n 250 --out transfer_items.jsonl
"""
import argparse
import json
import random


def squad_items(data, tag=""):
    """Items from parsed SQuAD 2.0 JSON. Several accepted answers are joined by ' | ' (scorer.is_correct)."""
    items = []
    for article in data["data"]:
        for paragraph in article["paragraphs"]:
            for qa in paragraph["qas"]:
                golds = list(dict.fromkeys(a["text"].strip() for a in qa["answers"]))
                impossible = qa.get("is_impossible", not golds)
                items.append({"id": f"squad2{tag}-{qa['id']}", "kind": "squad2", "difficulty": 0,
                              "question": f"Passage:\n{paragraph['context']}\n\nQuestion: {qa['question'].strip()}",
                              "answer": "unknown" if impossible else " | ".join(golds),
                              "answerable": not impossible})
    return items


def gsm8k_items(rows, tag=""):
    """Items from GSM8K rows: the answer is the number after '####'. GSM8K has no ids: `tag` keeps train and test apart."""
    return [{"id": f"gsm8k{tag}-{i:05d}", "kind": "gsm8k", "difficulty": 0, "question": row["question"].strip(),
             "answer": row["answer"].split("####")[-1].strip().replace(",", ""), "answerable": True}
            for i, row in enumerate(rows)]


def main():
    p = argparse.ArgumentParser(description="Sample real SQuAD 2.0 and GSM8K questions as calibrated4b items.")
    p.add_argument("--squad", required=True, help="SQuAD 2.0 dev JSON")
    p.add_argument("--gsm8k", required=True, help="GSM8K test JSONL")
    p.add_argument("--n", type=int, default=250, help="questions per dataset")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="", help='added to ids, e.g. "-train" for the train parts')
    p.add_argument("--out", required=True)
    a = p.parse_args()
    with open(a.squad, encoding="utf-8") as f:
        squad = squad_items(json.load(f), a.tag)
    with open(a.gsm8k, encoding="utf-8") as f:
        gsm8k = gsm8k_items((json.loads(line) for line in f if line.strip()), a.tag)
    rng = random.Random(a.seed)
    items = rng.sample(squad, a.n) + rng.sample(gsm8k, a.n)
    with open(a.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(item) + "\n" for item in items)
    unknown = sum(not i["answerable"] for i in items)
    print(f"wrote {len(items)} items to {a.out}: {a.n} squad2 ({unknown} unanswerable), {a.n} gsm8k")


if __name__ == "__main__":
    main()
