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
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
- config_name: stage1_sft
  data_files: stage1/sft_train.jsonl
- config_name: stage2_grpo_prompts
  data_files: stage2/grpo_items.jsonl
---

# Calibration SFT data for qwen3-4b-calibrated

> Made for the **White Circle Halo Competition** (post-training track `ft-hf`), trained with [Halo](https://github.com/whitecircle/halo).

The 2,463 chat examples used to train
[zbibaka/qwen3-4b-calibrated](https://huggingface.co/zbibaka/qwen3-4b-calibrated) (final calibration SFT step,
Halo recipe `sft_cal.yaml`). Each reply ends with `Answer: …` and `Confidence: …`, where the confidence is an honest
estimate of how often the model gets that question right.

## Fields

| field | meaning |
|---|---|
| `messages` | system prompt, user question (often with a passage), assistant reply |
| `confidence_target` | the confidence written in the reply (the training label) |
| `share_correct` | share of 8 samples from the model that were right on this question |
| `kind` | `squad2`, `gsm8k`, `arith`, or a generated passage (`passage`) |
| `difficulty`, `id` | generator difficulty level and a stable row id |

## Composition

| group | rows | label range (mean) | source |
|---|---|---|---|
| generated passages | 800 | 0.50–1.00 (0.99) | synthetic facts, some reworded |
| contradicting passages | 700 | 0.24–0.74 (0.47) | synthetic passages that state two conflicting facts |
| SQuAD 2.0 | 750 | 0.35–0.85 (0.70) | `squad_v2` train split, incl. unanswerable questions |
| arithmetic | 163 | 0.38–0.88 (0.76) | synthetic |
| GSM8K | 50 | 0.37–0.87 (0.74) | `gsm8k` train split |

## How the labels were made

1. Sample the model 8 times per question and grade each answer: `share_correct`.
2. Shrink toward the mean of the row's group (empirical-Bayes prior, a = 8):
   `label = (8 · share_correct + 8 · group_mean) / 16`.
   Raw shares of 0/8 or 8/8 taught the model to say 0 or 1 far too often; shrinking keeps it honest.
3. Write the label into the reply's `Confidence:` line.

At training time 500 rows of `HuggingFaceH4/ultrachat_200k` (train_sft) were mixed in so general chat skills hold;
they are not included here.

## Earlier stages

The final model is the third Halo stage; the data of the first two is here too, so the whole chain can be rerun.

| config | rows | used by | what it is |
|---|---|---|---|
| `default` (`data/train.jsonl`) | 2,463 | stage 3, `sft_cal.yaml` | the calibration rows above |
| `stage1_sft` | 5,533 | stage 1, `sft_lora.yaml` (+800 UltraChat rows) | base model's own replies, label = raw share right of 8 samples (generated passages and arithmetic, SQuAD 2.0 and GSM8K train) |
| `stage2_grpo_prompts` | 950 | stage 2, `grpo_calib.yaml` | GRPO prompts with answers: hard questions, 200 with conflicting facts, 50 reworded |

Stage 1's raw labels were 91% exactly 1.0, which taught the model to say "100%" for everything; that is why stage 3
shrinks its labels.

## Licence

SQuAD 2.0 rows are CC BY-SA 4.0, GSM8K rows are MIT; the synthetic rows are released under CC BY-SA 4.0 with the rest.

## Limitations

- Short-answer QA only; labels reflect this one model's accuracy and do not transfer to other models.
- The contradiction generator is also used in the stress test, so that half of the stress test is not fully unseen.
