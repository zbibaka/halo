# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Best-use tracks: modal
- Team lead: @zbibaka
- Branch of the public fork that holds the final code: work

## What changed and why

Qwen3-4B-Instruct-2507 is post-trained with Halo to end every answer with `Confidence: <p>`, the probability that the
answer is right, and to mean it. Three Halo stages, all LoRA on one GPU: SFT on its own replies labelled with honest
confidence (`sft_lora.yaml`), GRPO with a reward of correctness plus a Brier calibration term through a custom
`calibrated_qa` environment (`grpo_calib.yaml`, `calibration_env.py`), then a final SFT (`sft_cal.yaml`) whose labels
are the model's own 8-sample share right, shrunk toward the mean of the question's kind so it stops saying 0 or 1.
A user can trust a high confidence and double-check a low one. Everything is in `competition/calibrated4b`.

## Result

Headline: Brier score of the stated confidence on the stress set (500 contradicting and reworded passages), lower is
better: base 0.518, ours 0.113. vLLM, temperature 0.7, sampling seeds 0, 1, 2 (3 repeats), first answer scored, both
models on the same harness (HF Jobs H200, vLLM 0.35); training seed 42.

| set (500 items each) | Brier | AUROC | ECE | accuracy | wrong but ≥90% sure |
|---|---|---|---|---|---|
| stress | 0.518 → 0.113 | 0.417 → 0.787 | 0.530 → 0.156 | 0.547 → 0.792 | 0.430 → 0.058 |
| real (SQuAD 2.0 dev, GSM8K test) | 0.283 → 0.123 | 0.651 → 0.777 | 0.283 → 0.049 | 0.792 → 0.824 | 0.197 → 0.000 |
| generated | 0.158 → 0.040 | 0.585 → 0.837 | 0.145 → 0.077 | 0.937 → 0.975 | 0.057 → 0.001 |

No metric got worse. Training data vs eval: 0 exact duplicates on all three sets, largest 5-gram Jaccard 0.206.

## How to reproduce

```bash
python scripts/training/sft.py competition/calibrated4b/sft_cal.yaml
```

One H200, about 10 minutes, Halo image. It starts from the stage-2 model `zbibaka/qwen3-4b-calibrated-grpo` and the
data `zbibaka/qwen3-4b-calibrated-sft`; the earlier stages are in `competition/calibrated4b/README.md`. Score a model
(one GPU, image with vLLM): `bash competition/calibrated4b/eval.sh <model> results/<name>`, data
`zbibaka/qwen3-4b-calibrated-eval`.

## What it builds on

- [RLCR](https://arxiv.org/abs/2507.16806) (Damani et al. 2025): the GRPO reward, correctness plus a Brier calibration
  term, and the confidence-weighted vote follow it. Ours adds the self-sampled, shrunken-label SFT stage on top.
- [SQuAD 2.0](https://huggingface.co/datasets/rajpurkar/squad_v2) and [GSM8K](https://huggingface.co/datasets/openai/gsm8k):
  train splits in the training data, dev/test splits in the real eval set.
- [UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k): 800 and 500 chat rows in the SFT stages.
- Halo's SFT and environment GRPO scripts.

## Limits

Short-answer QA only. Modest in the middle: when it says 60–90% it is right about 99% of the time. On the stress set
ECE is still 0.156 and AUROC 0.79. The contradiction generator also made training rows, so half of the stress set is
not fully unseen. On easy generated questions it still loses to always saying its accuracy (Brier 0.040 vs 0.024).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @zbibaka, 2026-12-04
