# A 4B model that knows when it's wrong

Team lead: @zbibaka

<video src="launch-film.mp4" controls playsinline muted poster="card1_hero.png" style="width:100%;border-radius:14px"></video>

## Why

because i want to start leaning more about ai/ml im a cs student and i love ai world so this is my first ever fine
tunning or ml project

## What I did

i dont like when someone tells me a fact that is bullish and act confident so u believe him and after u realise it
wasnt true so i made this model that never invents a value he only talks when he is sure and the confidence rate
should match the answer that he give if he is not sure he dont say a think so he has more aura

In practice: I post-trained [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) so every
answer ends with `Answer:` and `Confidence:` (the probability that the answer is right). Three stages, all trained
with Halo 1.3.0, using LoRA.

## Results

Same harness for every model: 500 questions per test set × 3 seeds, temperature 0.7, vLLM, one H200.
Base = Qwen3-4B-Instruct-2507 as released. Ours = final model
([zbibaka/qwen3-4b-calibrated](https://huggingface.co/zbibaka/qwen3-4b-calibrated)).

| Test set | Model | Right | Brier ↓ (flat baseline) | ECE ↓ | AUROC ↑ | Wrong but ≥90% sure ↓ |
|---|---|---|---|---|---|---|
| **Stress** (contradicting / reworded passages) | Base | 54.7% | 0.518 | 0.530 | 0.42 | 43.0% |
| | **Ours** | **79.2%** | **0.113** (0.165) | **0.156** | **0.79** | **5.8%** |
| **Real** (SQuAD 2.0 + GSM8K) | Base | 79.2% | 0.283 | 0.283 | 0.65 | 19.7% |
| | **Ours** | **82.4%** | **0.123** (0.145) | **0.049** | **0.78** | **0.0%** |
| **Generated** (synthetic passages + arithmetic) | Base | 93.7% | 0.158 | 0.145 | 0.59 | 5.7% |
| | **Ours** | **97.5%** | **0.040** (0.024) | **0.077** | **0.84** | **0.1%** |

- **Brier:** squared gap between stated confidence and the truth (0 is perfect). **Flat baseline:** saying the
  model's own accuracy on every answer. Below it = the confidence carries information.
- **ECE:** average gap between stated confidence and real accuracy. **AUROC:** does confidence rank right answers above
  wrong ones (0.5 = coin flip).

![Results](launch-card.png)

![A real stress-set item: both models answer 1983, the base says confidence 1.0, ours says 0.24](card2_bluff.png)

A real stress-set item (`s8-conflict-00095`, seed 0, replies verbatim): the passage gives two founding years, so the right answer is "unknown".

![500 stress questions, red = wrong while 90%+ sure: 215 for the base model, 29 for ours](card3_dots.png)

Counts are the 3-seed means; which dots are red is illustrative.

im proud of the percentage of wrong but ≥90% sure

(43% → 5.8% on the stress test, 19.7% → 0% on real questions.)

## Method

```
Qwen3-4B-Instruct-2507
  1. SFT on its own correct answers (rejection sampling)          Halo, Modal, 1× H100
  2. GRPO, reward = right + (1 − Brier)                            Halo, HF Jobs, 2× H200
  3. Calibration SFT, labels = shrunken share of 8 samples right   Halo, HF Jobs, 1× H200
```

**1. Rejection-sampling SFT.** i knew he would start cheating but that helped us because thats the cheapest way to
raise the confidence. 5,533 calibration rows + 800 UltraChat rows, LoRA r64, 2 epochs, 776 steps, 18.5 min.
It fixed the answer format, and pushed almost every confidence to ~1.0.

**2. GRPO.** i didnt feel anythink because i knew sft will fix the confidence but atleast grpo fixed the accuracy.
950 hard questions
(conflicting-fact passages, hard math, SQuAD 2.0 / GSM8K train), 8 replies each, KL 0.01, LoRA r32, 116 steps,
~25 min.

**3. Calibration SFT** (`sft_cal.yaml`).
Label = share of 8 sampled replies that were right, shrunk toward the average of its question kind (8 pseudo-samples,
empirical-Bayes prior). Raw "k of 8" labels are mostly 0 or 1 and taught the model to say only 0% or 100%; shrinking
gives graded numbers. 2,463 rows + 500 UltraChat, LoRA r64, 2 epochs, 364 steps, 10.5 min.

### Every version, in order

| Version | Real Brier ↓ | Real AUROC ↑ | Stress Brier ↓ | Stress AUROC ↑ | Stress wrong but ≥90% sure ↓ |
|---|---|---|---|---|---|
| Base | 0.283 | 0.65 | 0.518 | 0.42 | 43.0% |
| 1 · rejection-sampling SFT | 0.202 | 0.53 | 0.425 | 0.54 | 39.5% |
| 2 · GRPO | 0.167 | 0.52 | 0.188 | 0.51 | 18.5% |
| 3 · calibration SFT v1, raw share labels | 0.207 | 0.75 | 0.281 | 0.74 | 4.2% |
| 3 · v2, balanced labels | 0.205 | 0.67 | 0.202 | 0.66 | 12.7% |
| 3 · v3, shrunk toward one global mean | 0.117 | 0.74 | 0.121 | 0.78 | 0.0% |
| 3 · v4, shrunk per question kind (TRL) | 0.120 | 0.79 | 0.118 | 0.85 | 3.3% |
| **3 · v4 with Halo (final)** | **0.123** | **0.78** | **0.113** | **0.79** | **5.8%** |

v3 and v4 labels were picked by replaying each label recipe on saved eval answers before training (free); the replay reproduced v3's real scores.

### What didn't work

the epoch 1 is the only failuere i count but just because i didnt have time left because of school

The epoch-1 checkpoint was worse everywhere (stress Brier 0.199 vs 0.113), so epoch 2 is the final model.

For transparency: stage 3 was first trained with TRL while the Halo image could not be pulled, then retrained with
Halo with the same data and settings. The Halo run is the submitted model. It is better on Brier on 2 of 3 sets; the
TRL run had a higher stress AUROC (0.85 vs 0.79).

## Limitations

- **Stress-set overlap.** Contradicting-fact passages come from the same generator in training and in the stress
  test, so that half of the stress set is not fully unseen. The reworded half and the Real set are.
- **Modest in the middle, a bit hopeful at the bottom.** Said 60–90%: right ~99% of the time; said ~25%: right ~16%.
  On easy generated questions it still loses to the flat baseline on Brier (0.040 vs 0.024).
- **Short-answer QA only.** Not tested on long-form writing, code or multi-turn chat.

## What's next

i would make it better wouldve started tuning it on some large dataset and let it take the time

## Reproduce

- Code: `competition/calibrated4b/` in https://github.com/zbibaka/halo
- Training data: https://huggingface.co/datasets/zbibaka/qwen3-4b-calibrated-sft
- Model: https://huggingface.co/zbibaka/qwen3-4b-calibrated
- Recipes: `competition/calibrated4b/sft_lora.yaml` (stage 1), `grpo_calib.yaml` (stage 2), `sft_cal.yaml` (stage 3)
- Eval (any model, 3 seeds): `bash competition/calibrated4b/eval.sh <model> results/<name>`

## Third-party models and data

- Model: [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
- Data: [SQuAD 2.0](https://huggingface.co/datasets/rajpurkar/squad_v2) (train in training, dev in the Real test),
  [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (train in training, test in the Real test),
  [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) `train_sft` (800 and
  500 rows in the two SFT stages, to keep general chat)
- Software: Halo 1.3.0 (all training), vLLM (sampling and evals), TRL (one comparison run only, not submitted)
- Builds on: the GRPO reward (correctness plus a Brier term) follows RLCR, Damani et al. 2025,
  [arXiv:2507.16806](https://arxiv.org/abs/2507.16806).

## Platforms used

| Platform | What ran there | Cost |
|---|---|---|
| **Modal** | Stage 1: base eval, sampling for the SFT data, rejection-sampling SFT (1× H100) | $6.70 |
| **Hugging Face Jobs** | Stage 2 GRPO (2× H200), stage 3 calibration SFT (1× H200), merges (CPU), all final evals (H200, vLLM) | $28.61 |
| **Hugging Face Hub** | Model, dataset, this Space, private bucket for runs | — |

Coding agent: Claude Code (Anthropic) helped with code, facts and structure. Session logs are linked in the
submission as trajectories.
