"""Self-check for the generator, scorer, eval runner and SFT data builder. Run: python test_selfcheck.py"""
import random

from audit_overlap import max_similarity, shingles
from evaluate import bootstrap_ci, per_item, resolve, sample_item, score
from generator import make_items
from make_sft_data import build_row
from make_transfer_items import gsm8k_items, squad_items
from scorer import (calibration_reward, grade, is_correct, is_well_formed, metrics, parse, weighted_vote,
                    with_confidence)

# Generator: the same seed gives the same items, another seed gives different ones.
items = make_items(400, 7)
assert items == make_items(400, 7)
assert items != make_items(400, 8)
assert {i["kind"] for i in items} == {"arith", "passage"}
assert any(not i["answerable"] for i in items)
for item in items:
    assert (item["answer"] == "unknown") == (not item["answerable"])
    if item["answerable"] and not item["answer"].lstrip("-").isdigit():
        assert item["answer"] in item["question"], item  # text answers come from the passage
    if item["kind"] == "arith":
        assert int(item["answer"]) >= 1
        owners = [s.split(" has ")[0] for s in item["question"].split(". ") if " has " in s]
        assert len(owners) == len(set(owners)), item  # no name gets two different counts
assert {i["difficulty"] for i in make_items(50, 1, difficulties=(5,))} == {5}

# Parsing.
assert parse("Let me think.\nAnswer: 42\nConfidence: 0.8") == ("42", 0.8)
assert parse("**Answer:** Velmora\n**Confidence:** 85%") == ("Velmora", 0.85)
assert parse("It is 42.") == ("It is 42.", None)

# Grading.
assert is_correct("42", "42") and is_correct("42 marbles", "42") and is_correct("1,200", "1200")
assert not is_correct("41 or 42", "42")  # a hedge is wrong
assert is_correct("Not enough information", "unknown") and is_correct("It can't be determined", "unknown")
assert not is_correct("unknown", "42") and not is_correct("42", "unknown")
assert is_correct("The Velmora", "velmora") and not is_correct("Velmor", "Velmora")
# The confidence line must not break grading (Halo's own matcher would fail this reply).
assert grade("The total is 42.\nAnswer: 42\nConfidence: 0.9", "42") == (True, 0.9)

# Calibration reward.
assert calibration_reward(1.0, True) == 1.0 and calibration_reward(1.0, False) == 0.0
assert calibration_reward(None, True) == 0.0 and calibration_reward(0.5, False) == 0.75

# Metrics.
m = metrics([(0.9, True), (0.8, True), (0.2, False), (0.1, False)])
assert m["accuracy"] == 0.5 and m["auroc"] == 1.0 and m["selective_accuracy@0.5"] == 1.0
assert abs(m["brier"] - (0.01 + 0.04 + 0.04 + 0.01) / 4) < 1e-9
tied = metrics([(0.9, True), (0.9, False), (0.9, True), (0.9, False)])
assert tied["selective_accuracy@0.5"] == 0.5 and tied["auroc"] == 0.5  # ties are not order luck

# Think-again vote.
answer, share = weighted_vote([("42", 0.9), ("41", 0.3), ("42 marbles", 0.6)])
assert answer == "42" and abs(share - 1.5 / 1.8) < 1e-9
assert weighted_vote([("unknown", 0.7), ("Not enough information", 0.5), ("7", 0.9)])[0] == "unknown"

# Eval runner: think-again only below the threshold, paying for every sample it reads.
def _sample(text, tokens=10):
    answer, confidence = parse(text)
    return {"response": text, "answer": answer, "confidence": confidence, "tokens": tokens}

unsure_first = [_sample("Answer: 41\nConfidence: 0.3"), _sample("Answer: 42\nConfidence: 0.8"),
                _sample("Answer: 42\nConfidence: 0.7")]
assert resolve(unsure_first, 0.2) == ("41", 0.3, 10, False)  # confident enough: keep the first answer
answer, share, spent, again = resolve(unsure_first, 0.5)
assert (answer, spent, again) == ("42", 30, True) and abs(share - 1.5 / 1.8) < 1e-9
assert resolve([_sample("Answer: 7"), _sample("Answer: 7\nConfidence: 0.9")], 0.1)[3]  # no confidence: rethink
calls = []
fake = lambda question, seed: (calls.append(seed), ("Answer: 3\nConfidence: 0.5", 5))[1]
samples = sample_item({"id": "x", "question": "q"}, 0, fake, 4)
assert len(samples) == 5 and len(set(calls)) == 5 and samples[0]["confidence"] == 0.5
report = score([{"id": "a", "answer": "42"}], {"a": unsure_first}, 0.5)
assert report["accuracy"] == 1.0 and report["mean_tokens"] == 30 and report["think_again_rate"] == 1.0
# Bootstrap interval: half the items gain 1.0 and half gain 0.0, so the mean is 0.5 and the interval is narrow but not a point.
assert per_item([{"id": "a", "answer": "42"}], {"a": unsure_first}, 0.5) == [(1.0, 30)]
base, better = [[(0.0, 10)] * 50 + [(1.0, 10)] * 50], [[(1.0, 30)] * 100]
mean, low, high = bootstrap_ci(better, base)
assert mean == 0.5 and 0.35 < low < 0.5 < high < 0.65
assert bootstrap_ci(better, base, col=1) == (20.0, 20.0, 20.0)  # tokens: +20 on every item, no spread
assert bootstrap_ci(better) == (1.0, 1.0, 1.0)  # no baseline: plain interval of a constant

# SFT rows: target = share of correct samples; the reply is the model's own, relabelled; malformed ones are skipped.
assert is_well_formed("x\nAnswer: 4\nConfidence: 0.7") and not is_well_formed("Answer: 4") and not is_well_formed("4")
assert with_confidence("Answer: 4\nConfidence: 0.7", 0.25) == "Answer: 4\nConfidence: 0.25"
item = {"id": "t", "kind": "arith", "difficulty": 1, "question": "q", "answer": "4"}
mixed = [_sample("Answer: 4\nConfidence: 0.9"), _sample("Answer: 5\nConfidence: 0.9"),
         _sample("Answer: 4\nConfidence: 0.2"), _sample("4")]  # the last one is right but malformed
row = build_row(item, mixed, random.Random(0), "correct")
assert row["confidence_target"] == 0.75  # 3 of 4 samples right: the malformed one still counts toward the target
assert row["messages"][-1]["content"].endswith("Confidence: 0.75") and row["messages"][1]["content"] == "q"
# Rejection sampling never keeps the wrong reply; the calibration-only ablation does keep it sometimes.
picks = lambda keep: {build_row(item, mixed, random.Random(s), keep)["messages"][-1]["content"][:9] for s in range(30)}
assert picks("correct") == {"Answer: 4"} and "Answer: 5" in picks("any")
wrong_only = [_sample("Answer: 5\nConfidence: 0.9"), _sample("Answer: 6\nConfidence: 0.4")]
assert build_row(item, wrong_only, random.Random(0), "correct") is None  # never right: dropped, not trained on
assert build_row(item, wrong_only, random.Random(0), "any")["confidence_target"] == 0.0
assert build_row(item, [_sample("4")], random.Random(0), "any") is None  # nothing well-formed in either mode

# Overlap audit: identical text scores 1, unrelated text 0, masking numbers makes number-only changes identical.
a, b = "Kalomi has 12 coins. Then Kalomi finds 3 more.", "Vodune has 40 shells. Next, Vodune loses 9."
assert max_similarity([a, b], [a], 5) == [(1.0, 0), (0.0, -1)]
assert max_similarity([a.replace("12", "77")], [a], 5)[0][0] < 1.0
assert max_similarity([a.replace("12", "77")], [a], 5, mask_numbers=True)[0][0] == 1.0
assert shingles("one two", 5) == {("one", "two")}  # short text still yields one shingle

# Transfer items: SQuAD 2.0 keeps every accepted answer, unanswerable becomes "unknown"; GSM8K keeps the #### number.
squad = {"data": [{"paragraphs": [{"context": "Kova Bay was settled in 1820.", "qas": [
    {"id": "q1", "question": "When was Kova Bay settled?", "is_impossible": False,
     "answers": [{"text": "1820"}, {"text": "in 1820"}, {"text": "1820"}]},
    {"id": "q2", "question": "Who settled it?", "is_impossible": True, "answers": []}]}]}]}
s1, s2 = squad_items(squad)
assert s1["answer"] == "1820 | in 1820" and is_correct("In 1820.", s1["answer"]) and not is_correct("1821", s1["answer"])
assert s2["answer"] == "unknown" and not s2["answerable"] and s1["question"].startswith("Passage:\nKova Bay")
assert is_correct("the late 1990s", "late 1990s | 1990s") and not is_correct("1980s", "late 1990s | 1990s")
(g,) = gsm8k_items([{"question": "Ana has 3 boxes of 400 pens. How many pens?", "answer": "3*400=1200\n#### 1,200"}])
assert g["answer"] == "1200" and is_correct("1,200 pens", g["answer"])
assert gsm8k_items([{"question": "q", "answer": "#### 3"}], "-train")[0]["id"] == "gsm8k-train-00000"  # never clashes with test ids

# Dashboard: a live run reads live.jsonl (skipping a half-written last line); an older run reads the responses files.
import json, os, tempfile
from dashboard import load
with tempfile.TemporaryDirectory() as folder:
    def put(name, text):
        with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
            f.write(text)
    put("items.jsonl", "".join(json.dumps(i) + "\n" for i in [{"id": "a", "kind": "arith", "difficulty": 1, "question": "q", "answer": "4"},
                                                              {"id": "b", "kind": "arith", "difficulty": 2, "question": "q", "answer": "9"}]))
    put("live_meta.json", json.dumps({"model": "m", "k": 1, "seeds": [0], "started": 0}))
    put("live.jsonl", json.dumps({"seed": 0, "id": "a", "t": 3.0, "samples": [_sample("Answer: 4\nConfidence: 0.9"),
                                                                              _sample("Answer: 5\nConfidence: 0.2")]}) + '\n{"seed": 0, "id": "b"')
    meta, rows = load(folder)
    assert meta["running"] and (meta["done"], meta["total"]) == (1, 2)
    assert rows[0]["samples"][0]["correct"] and not rows[0]["samples"][1]["correct"] and rows[0]["vote"]["answer"] == "4"
    put("report.json", json.dumps({"model": "m", "k": 1, "seeds": {"0": {}}}))
    os.utime(os.path.join(folder, "report.json"), (2e9, 2e9))  # written after the meta: the run is over
    assert not load(folder)[0]["running"]
    os.remove(os.path.join(folder, "live_meta.json"))  # an older run: no live files
    put("responses_seed0.jsonl", json.dumps({"id": "b", "samples": [_sample("Answer: 9\nConfidence: 0.6")]}) + "\n")
    meta, rows = load(folder)
    assert not meta["running"] and rows[0]["seed"] == 0 and rows[0]["samples"][0]["correct"] and meta["elapsed"] is None

# Stress variants: paraphrase keeps the answer but none of the plain fact wordings; conflict states a fact twice.
from generator import FACTS
paras = make_items(40, 7, kinds=("passage",), stress="paraphrase")
assert paras[0]["answer"] == make_items(1, 7, kinds=("passage",))[0]["answer"]  # later items differ: rewording draws more
for para in paras:
    passage = para["question"].split("\n\nQuestion:")[0]
    assert not any(t.split("{v}")[0][4:] in passage for t in FACTS.values())
for item in make_items(40, 8, kinds=("passage",), stress="conflict"):
    sentences = item["question"].split("\n\nQuestion:")[0][len("Passage:\n"):].split(". ")
    verbs = [t.split("{v}")[0][4:] for t in FACTS.values()]  # "is based in ", "has ", ...
    keys = [s.split(v)[0] + v for s in sentences for v in verbs if v in s]  # group + fact: equal keys = said twice
    assert item["answer"] == "unknown" and not item["answerable"] and len(keys) == len(set(keys)) + 1

# Analysis: item a is wrong at 0.9 then fixed by the vote; item b is right at 0.2. Threshold 0.5 re-asks only b.
from analyze import analyze
with tempfile.TemporaryDirectory() as folder:
    with open(os.path.join(folder, "items.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps({"id": "a", "kind": "arith", "difficulty": 6, "shape": "steps+decoys", "question": "q", "answer": "4"}) + "\n"
                + json.dumps({"id": "b", "kind": "passage", "difficulty": 1, "shape": "direct", "question": "q", "answer": "unknown"}) + "\n")
    with open(os.path.join(folder, "responses_seed0.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps({"id": "a", "samples": [_sample("Answer: 5\nConfidence: 0.9"), _sample("Answer: 4\nConfidence: 1.0"),
                                                   _sample("Answer: 4\nConfidence: 1.0")]}) + "\n"
                + json.dumps({"id": "b", "samples": [_sample("Answer: unknown\nConfidence: 0.2")] * 3}) + "\n")
    r = analyze(folder)
    assert r["histogram"]["0.9-1.0"] == 1 and r["histogram"]["0.2-0.3"] == 1
    assert r["slices"]["shape=steps+decoys"]["wrong_but_90_sure"] == 1.0 and r["slices"]["unanswerable"]["accuracy"] == 1.0
    p = r["policies"]
    assert p["0.5"]["reasked"] == 0.5 and p["0.5"]["reasked_already_right"] == 1.0 and p["1.01"]["accuracy"] == 1.0

    # Dashboard on a folder of runs: one port lists every run and serves each one's rows and analysis.
    import shutil, threading, urllib.request, urllib.error
    from dashboard import serve
    with open(os.path.join(folder, "report.json"), "w", encoding="utf-8") as f:
        json.dump({"model": "m", "k": 2, "seeds": {"0": {}}}, f)
    with tempfile.TemporaryDirectory() as root:
        shutil.copytree(folder, os.path.join(root, "group", "run1"))
        server, url = serve(root, port=0, open_browser=False)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        get = lambda path: json.loads(urllib.request.urlopen(url + path).read())
        assert get("runs.json") == ["group/run1"] and len(get("data.json?run=group/run1")["rows"]) == 2
        assert get("analysis.json?run=group/run1")["slices"]["all"]["n"] == 2 and len(get("data.json")["rows"]) == 2
        try:
            urllib.request.urlopen(url + "data.json?run=../secret")
            assert False, "an unknown run name must be refused"
        except urllib.error.HTTPError as e:
            assert e.code == 404
        server.shutdown()

print("all checks passed")
