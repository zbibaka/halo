---
license: cc-by-sa-4.0
language:
- en
task_categories:
- question-answering
tags:
- calibration
- confidence
- halo-competition
configs:
- config_name: gen
  data_files: gen.jsonl
- config_name: real
  data_files: real.jsonl
- config_name: stress
  data_files: stress.jsonl
---

# Calibration eval sets for qwen3-4b-calibrated

> Made for the **White Circle Halo Competition** (post-training track `ft-hf`), trained with [Halo](https://github.com/whitecircle/halo).

Three sets of 500 short-answer questions that score how well a model's stated confidence matches how often it is
right. Used for every number on [zbibaka/qwen3-4b-calibrated](https://huggingface.co/zbibaka/qwen3-4b-calibrated).
Score any model with `bash competition/calibrated4b/eval.sh <model> results/<name>` from the Halo repository.

| set | items | what it is | made by |
|---|---|---|---|
| `gen` | 500 | generated passages (250) and multi-step arithmetic (250), difficulty 1–8 | `generator.py`, seed 0 |
| `real` | 500 | SQuAD 2.0 dev (250, about half unanswerable) and GSM8K test (250) | `make_transfer_items.py` |
| `stress` | 500 | reworded passages (250, seed 7) and passages with two conflicting facts (250, seed 8) | `generator.py`, `stress=` |

Fields: `id`, `kind`, `question` (passage included), `answer`, `answerable`, `difficulty`; `stress` and `shape` on the
generated sets.

None of these questions is in the training data: 0 exact duplicates against the training items, largest 5-gram
Jaccard 0.206 (`gen`), 0.097 (`real`), 0.055 (`stress`) (`audit_overlap.py`). The contradiction generator also made
training rows, so `stress` is not fully unseen in style.

SQuAD 2.0 rows are CC BY-SA 4.0, GSM8K rows are MIT; the generated rows are released under CC BY-SA 4.0.
