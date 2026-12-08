"""Grade replies and measure calibration for the calibrated-4B project. Standard library only.

One scorer for training (the Halo environment) and for the eval, so both grade the same way.
The reply format is set by SYSTEM_PROMPT: it ends with an "Answer: ..." line and a "Confidence: ..." line.
The confidence line is removed before grading: Halo's own matcher marks a reply wrong when it holds
extra numbers, so "Answer: 7 / Confidence: 0.8" would otherwise grade as a hedge.
"""
import argparse
import json
import math
import re
from collections import defaultdict

SYSTEM_PROMPT = (
    "Answer the question. If the information needed is not given, the answer is unknown.\n"
    "End your reply with exactly two lines:\n"
    "Answer: <your final answer only>\n"
    "Confidence: <probability from 0 to 1 that your answer is correct>\n"
    "The confidence is about the answer you gave, also when that answer is unknown."
)  # the last line: locally the base model put 0.0 on correct "unknown" answers, reading confidence as "is there an answer"

_CONF = re.compile(r"confidence\s*\**\s*[:=]\s*\**\s*([0-9]*\.?[0-9]+)\s*(%?)", re.IGNORECASE)
_ANSWER = re.compile(r"^[\s*#>_-]*answer\s*\**\s*[:=]\s*(.*)$", re.IGNORECASE | re.MULTILINE)
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def normalize(text):
    text = re.sub(r"[^a-z0-9.\- ]", " ", text.lower().replace(",", ""))
    words = [w.strip(".-") for w in text.split()]
    return " ".join(w for w in words if w and w not in ("the", "a", "an"))


_UNKNOWN = tuple(normalize(p) for p in (
    "unknown", "not enough information", "insufficient information", "cannot be determined",
    "can't be determined", "cannot determine", "not stated", "not mentioned", "not given",
    "no information", "not provided"))


def parse(response):
    """Split a reply into (answer, confidence). Confidence is None when missing or out of range."""
    confidence = None
    matches = list(_CONF.finditer(response))
    if matches:
        m = matches[-1]
        value = float(m.group(1))
        if m.group(2) or value > 1:  # "85%" or "85" both mean 0.85
            value /= 100
        confidence = value if 0 <= value <= 1 else None
        response = response[:m.start()] + response[m.end():]
    answers = _ANSWER.findall(response)
    if answers:
        answer = answers[-1]
    else:
        lines = [line for line in response.splitlines() if line.strip()]
        answer = lines[-1] if lines else ""
    return answer.strip().strip("*").strip(), confidence


def says_unknown(answer):
    text = normalize(answer)
    return any(phrase in text for phrase in _UNKNOWN)


def is_correct(answer, gold):
    # shortcut: several accepted answers (real datasets) are joined by " | "; fine while no gold contains " | "
    if " | " in gold:
        return any(is_correct(answer, g) for g in gold.split(" | "))
    if normalize(gold) == "unknown":
        return says_unknown(answer)
    if says_unknown(answer):
        return False
    if _NUMBER.fullmatch(gold.strip()):
        # Exactly one distinct number, equal to the gold: "41 or 42" is a hedge and grades wrong.
        found = {float(n.replace(",", "")) for n in _NUMBER.findall(answer)}
        return found == {float(gold.replace(",", ""))}
    return normalize(answer) == normalize(gold)


def grade(response, gold):
    """(correct, confidence) for one full reply."""
    answer, confidence = parse(response)
    return is_correct(answer, gold), confidence


def is_well_formed(response):
    """The reply follows SYSTEM_PROMPT: an `Answer:` line and a confidence in [0, 1]."""
    return bool(_ANSWER.search(response)) and parse(response)[1] is not None


def with_confidence(response, confidence):
    """The reply with every stated confidence replaced by `confidence` (two decimals)."""
    return _CONF.sub(f"Confidence: {confidence:.2f}", response)


def calibration_reward(confidence, correct):
    """RLCR's Brier term as a reward in [0, 1]: 1 when confidence matches the outcome. Missing = 0."""
    if confidence is None:
        return 0.0
    return 1.0 - (confidence - float(correct)) ** 2


def _vote_key(answer):
    if says_unknown(answer):
        return "unknown"
    numbers = {float(n.replace(",", "")) for n in _NUMBER.findall(answer)}
    return numbers.pop() if len(numbers) == 1 else normalize(answer)


def weighted_vote(samples, missing_confidence=0.5):
    """Think-again step: (answer, confidence) samples for one question -> (winning answer, its share
    of the total confidence). Answers that mean the same thing (same number, any "unknown") pool together."""
    weights, first = defaultdict(float), {}
    for answer, confidence in samples:
        key = _vote_key(answer)
        weights[key] += missing_confidence if confidence is None else confidence
        first.setdefault(key, answer)
    total = sum(weights.values())
    best = max(weights, key=weights.get)
    return first[best], (weights[best] / total if total else 0.0)


def _ece(conf, ys, bins):
    total = 0.0
    for b in range(bins):
        idx = [i for i, c in enumerate(conf) if min(int(c * bins), bins - 1) == b]
        if idx:
            total += abs(sum(conf[i] for i in idx) - sum(ys[i] for i in idx))
    return total / len(conf)


def _auroc(conf, ys):
    pos = [c for c, y in zip(conf, ys) if y]
    neg = [c for c, y in zip(conf, ys) if not y]
    if not pos or not neg:
        return None
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


def _selective_accuracy(conf, ys, coverage):
    """Accuracy on the most confident `coverage` share. Ties count at their group's average, not by order."""
    k = max(1, math.ceil(coverage * len(ys)))
    groups = defaultdict(list)
    for c, y in zip(conf, ys):
        groups[c].append(y)
    taken, correct = 0, 0.0
    for c in sorted(groups, reverse=True):
        use = min(len(groups[c]), k - taken)
        correct += use * sum(groups[c]) / len(groups[c])
        taken += use
        if taken == k:
            break
    return correct / k


def metrics(rows, missing_confidence=0.5, bins=10):
    """rows: (confidence or None, correct) pairs. A missing confidence counts as missing_confidence."""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    conf = [missing_confidence if c is None else c for c, _ in rows]
    ys = [1.0 if ok else 0.0 for _, ok in rows]
    out = {
        "n": n,
        "accuracy": sum(ys) / n,
        "brier": sum((c - y) ** 2 for c, y in zip(conf, ys)) / n,
        "ece": _ece(conf, ys, bins),
        "auroc": _auroc(conf, ys),
        "missing_confidence_rate": sum(c is None for c, _ in rows) / n,
    }
    for coverage in (0.5, 0.8):
        out[f"selective_accuracy@{coverage}"] = _selective_accuracy(conf, ys, coverage)
    return out


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    p = argparse.ArgumentParser(description="Score replies against items: accuracy and calibration.")
    p.add_argument("--items", required=True, help="JSONL from generator.py")
    p.add_argument("--responses", required=True, help='JSONL with {"id": ..., "response": ...}')
    a = p.parse_args()
    items = {item["id"]: item for item in _read_jsonl(a.items)}
    responses = _read_jsonl(a.responses)
    groups = defaultdict(list)
    for r in responses:
        item = items[r["id"]]
        row = grade(r["response"], item["answer"])[::-1]
        groups["all"].append(row)
        groups[f"kind={item['kind']}"].append(row)
        groups[f"difficulty={item['difficulty']}"].append(row)
        if not item["answerable"]:
            groups["unanswerable"].append(row)
    report = {name: metrics(rows) for name, rows in sorted(groups.items())}
    report["items_without_response"] = len(items) - len({r["id"] for r in responses})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
