---
license: apache-2.0
base_model: Qwen/Qwen3-4B-Instruct-2507
language: [en]
pipeline_tag: text-generation
tags: [calibration, confidence, uncertainty, grpo, sft, halo]
---

# Qwen3-4B Calibrated: a 4B model that knows when it's wrong

> Made for the **White Circle Halo Competition** (post-training track `ft-hf`), trained with [Halo](https://github.com/whitecircle/halo).

> i dont like when someone tells me a fact that is bullish and act confident so u believe him and after u realise it wasnt true so i made this model that never invents a value he only talks when he is sure and the confidence rate should match the answer that he give if he is not sure he dont say a think so he has more aura (in the author's words)

This model is [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), post-trained to end every
answer with an **honest confidence**: the probability that its own answer is correct. When it says 70%, it is right
about 70% of the time, so you can decide when to trust it, when to double-check, and when to ask again.

![Results](launch-card.png)

## Results

Same harness for every model: 500 questions per benchmark × 3 seeds, temperature 0.7, vLLM 0.35 on one H200.

| Benchmark | Model | Right | Brier ↓ (flat baseline) | AUROC ↑ | ECE ↓ | Wrong but ≥90% sure ↓ |
|---|---|---|---|---|---|---|
| **Stress** (contradicting / reworded passages) | Base | 54.7% | 0.518 (0.248) | 0.42 | 0.530 | 43.0% |
| | **Ours** | **79.2%** | **0.113** (0.165) | **0.79** | 0.156 | **5.8%** |
| **Real** (SQuAD 2.0 + GSM8K test) | Base | 79.2% | 0.283 (0.165) | 0.65 | 0.283 | 19.7% |
| | **Ours** | **82.4%** | **0.123** (0.145) | **0.78** | **0.049** | **0.0%** |
| **Generated** (synthetic passages + arithmetic) | Base | 93.7% | 0.158 (0.059) | 0.59 | 0.145 | 5.7% |
| | **Ours** | **97.5%** | **0.040** (0.024) | **0.84** | **0.077** | **0.1%** |

- **Brier score:** squared gap between the stated confidence and the truth (0 = perfect). The **flat baseline** says the
  model's own accuracy for every answer; a Brier below it means the confidence carries real information. Ours beats
  it on Real and Stress; the base model beats it nowhere.
- **AUROC:** does the confidence rank right answers above wrong ones? 0.5 = coin flip.
- **ECE:** average gap between stated confidence and actual accuracy.

## How to use it

Use this system prompt (the model was trained with it):

```text
Answer the question. If the information needed is not given, the answer is unknown.
End your reply with exactly two lines:
Answer: <your final answer only>
Confidence: <probability from 0 to 1 that your answer is correct>
The confidence is about the answer you gave, also when that answer is unknown.
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import re

name = "zbibaka/qwen3-4b-calibrated"  # final repo name to be chosen
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype="auto", device_map="auto")
SYSTEM = open("system_prompt.txt").read()  # the prompt above
messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Your question here"}]
enc = tok.apply_chat_template(messages, add_generation_prompt=True, return_dict=True,
                              return_tensors="pt").to(model.device)
out = model.generate(**enc, max_new_tokens=1024, temperature=0.7, do_sample=True)
reply = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
confidence = float(re.search(r"Confidence:\s*([0-9.]+)", reply).group(1))
```

**Reading the confidence** (measured on the stress test):
- **≥ 0.9:** right 89% of the time.
- **0.6–0.9:** right almost always (99%); the model is modest here (see Limitations).
- **≤ 0.3:** right only about 16% of the time: double-check, or ask again.

## How it was trained

```
Qwen3-4B-Instruct-2507
  → SFT on its own correct answers (rejection sampling, LoRA r64)
  → GRPO with a Brier-score reward (LoRA r32): accuracy up, but confidence collapsed to ~100%
  → calibration SFT with Halo (sft_cal.yaml, LoRA r64), confidence labels = share of 8 samples that were right,
    shrunk toward each question kind's average (empirical-Bayes prior)
```

- **Why the last step:** after SFT the model copies the shape of its confidence labels. Raw "k of 8 right" labels
  are mostly 0 or 1, so the model learned to say only 0% or 100%. Shrinking each label toward the average for its
  kind of question (8 pseudo-samples) gives honest, graded numbers.
- **Training data:** ~2,500 calibration rows (synthetic passages including contradicting facts, arithmetic, SQuAD 2.0
  and GSM8K *train* splits) plus 500 UltraChat rows to keep general chat. No eval question is in the training data
  (checked by an n-gram overlap audit).
- **Compute:** Modal (1× H100: base eval, stage-1 data sampling and SFT, about $6.70) and Hugging Face Jobs (H200: GRPO, calibration SFT, merges, all final evals, about $28.61).
- **Builds on:** the GRPO reward (correctness plus a Brier calibration term) follows
  [RLCR](https://arxiv.org/abs/2507.16806) (Damani et al., 2025, *Beyond Binary Rewards: Training LMs to Reason About
  Their Uncertainty*). Data: SQuAD 2.0, GSM8K, UltraChat 200k.

## Limitations

- **Modest in the middle, a bit hopeful at the bottom.** When it says 60–90% it is right ~99% of the time; when it
  says ~25% it is right ~16% of the time. On easy generated questions it still loses to the flat baseline on Brier
  (0.040 vs 0.024).
- **Stress test overlap.** Passages with contradicting facts come from the same generator in training and in the
  stress test, so that half of the stress test is not fully unseen. The reworded half and the Real benchmark are.
- **Short-answer QA only.** Tested on reading comprehension and math word problems with one final answer; not on
  long-form writing, code, or multi-turn chat.
- **The confidence describes this model's answer**, not the truth of the world: a confidently wrong source passage
  can still mislead it.

## Reproduce

Code: `competition/calibrated4b/` in [zbibaka/halo](https://github.com/zbibaka/halo/tree/work/competition/calibrated4b). Training data: [zbibaka/qwen3-4b-calibrated-sft](https://huggingface.co/datasets/zbibaka/qwen3-4b-calibrated-sft); eval items: [zbibaka/qwen3-4b-calibrated-eval](https://huggingface.co/datasets/zbibaka/qwen3-4b-calibrated-eval).
