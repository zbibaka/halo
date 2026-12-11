# calibrated4b

Generator and scorer for "the 4B that knows when it's wrong". Standard library Python only, no API calls.

```bash
python generator.py --n 500 --seed 0 --out eval_items.jsonl          # eval: seeds 0-99
python generator.py --n 20000 --seed 1000 --out train_items.jsonl    # training: seeds 1000+
python scorer.py --items eval_items.jsonl --responses responses.jsonl
python test_selfcheck.py
```

Eval of a served model (vLLM: `vllm serve Qwen/Qwen3-4B-Instruct-2507 --served-model-name base`), 3 seeds,
single pass plus think-again at every threshold from the same samples:

```bash
python evaluate.py --model base --base_url http://localhost:8000/v1 --n 500 --item_seed 0 --out results/base
```

It shows a live progress line and ends by writing `results/base/report.html`: headline numbers, a calibration
chart, the think-again accuracy-vs-cost curve, accuracy by difficulty and example replies. To put up to three runs
on one page: `python report_html.py results/base results/sft --out compare.html`.

Dashboard: add `--dashboard` to a local `evaluate.py` run and the browser opens a live page (tiles turn green or red
as answers land, live counters, calibration chart; click a tile for the full replies). For any finished run, older
ones too: `python dashboard.py results` serves every run under `results/` on one port (8800) with a run picker,
and adds the analyze.py tables (per question type, confidence histogram, think-again vs random). 127.0.0.1 only.

Analysis, offline, for any finished run: `python analyze.py results/base` prints a first-pass confidence histogram,
accuracy and calibration per kind, level, shape (`steps+decoys` = irrelevant numbers, `hop`/`compare`/`hop_compare` =
combining facts, unanswerable = a needed fact removed), the best constant-confidence baseline, and per threshold how
many items think again, how many of those were already right, and the same number re-asked at random (same cost).
Base model, 500 items x 3 seeds: confidences are almost only 0, 0.95 or 1.0, so thresholds 0.3-0.9 pick the same
items; Brier is worse than the constant baseline (0.152 vs 0.061 generated, 0.282 vs 0.162 SQuAD+GSM8K), mostly
because right "unknown" answers get confidence ~0; and on SQuAD+GSM8K think-again loses accuracy, since the
confidence-weighted vote drops those 0-confidence "unknown" answers (8 broken, 1 fixed).

On Modal (one H100 per job; base eval, SFT data, SFT training with `sft_lora.yaml`, tuned eval) the four commands
are at the top of `modal_jobs.py`. Needs `pip install modal` and `modal setup` on your machine first.

SFT data: 8 samples per training item from the served base model, confidence target = share correct. By default
rejection sampling keeps one of the model's own *correct* replies (items it never got right are dropped);
`--keep any` keeps a reply drawn right or wrong, the calibration-only ablation. Rows are Halo SFT rows
(`conversation_field: messages`), and the raw samples are saved beside them so the ablation needs no new sampling:

```bash
python evaluate.py ... --out results/base   # first, so results/base/items.jsonl exists to exclude
python make_sft_data.py --model base --n 4000 --item_seed 1000 --exclude results/base/items.jsonl --out sft_train.jsonl
python make_sft_data.py --from_samples sft_train.samples.jsonl --keep any --out sft_train_any.jsonl   # no server
```

GRPO with the `calibrated_qa` environment (`calibration_env.py`), inside the Halo image, next to a vLLM server:

```bash
PYTHONPATH=/workspace:/workspace/competition/calibrated4b torchrun --nproc_per_node=N competition/calibrated4b/train_grpo.py <config.yaml>
PYTHONPATH=/workspace:/workspace/competition/calibrated4b pytest competition/calibrated4b/test_calibration_env.py   # environment test, in the image
```

The GRPO run itself (`grpo_calib.yaml`) starts from the SFT model and trains on `make_grpo_items.py`'s 950 hard
questions (200 with conflicting facts, seeds 2000+, test questions excluded). It runs on Hugging Face Jobs, with a
vLLM rollout server and the trainer as two H200 jobs in one network group; each step prints its plan without `--go`:

```bash
python make_grpo_items.py --real real_train_items.jsonl --exclude results/*/items.jsonl --out grpo_items.jsonl
python hf_jobs.py upload --adapter checkpoints/sft-lora/checkpoint-776 --items grpo_items.jsonl --go
python hf_jobs.py merge --go    # SFT LoRA folded into the base: the GRPO starting point
python hf_jobs.py grpo --go     # then `hf jobs cancel` the server job once training ends
```

- Reply format: `scorer.SYSTEM_PROMPT` (ends with `Answer:` and `Confidence:` lines).
- `responses.jsonl` rows: `{"id": "s0-00001", "response": "...full model reply..."}`.
- Report: accuracy, Brier, ECE, AUROC, selective accuracy at 50% and 80% coverage, missing-confidence rate,
  overall and by kind, difficulty and unanswerable items.
- Train-vs-eval overlap: `python audit_overlap.py` (add `--mask_numbers` to compare templates only). On 4000
  training items (seed 1000) vs 500 eval items (seed 0), levels 1-8: 0 exact duplicates, max 5-gram Jaccard 0.27
  (near-duplicate starts at 0.8), 6.4% of eval items share a 13-word run with a training item. Those runs are template
  words around a year or small number, no names or facts (e.g. "founded in 1720 question how many more members does
  the group led by").
- Transfer test (real questions, never trained on): `make_transfer_items.py` turns SQuAD 2.0 dev (passages, half
  unanswerable) and GSM8K test (word problems) into items; download links in its docstring. Then
  `python evaluate.py --model base --items transfer_items.jsonl --out results/base-transfer`, same for the tuned model.
- Difficulty shift test: train on `--difficulties 1,2,3,4,5`, evaluate on 6 to 8.
- SFT data is the costly sampling job (4000 items x 8 samples): run it on `--n 100` first. It prints the mean and
  longest reply and how many hit `--max_tokens`; cut-off replies grade wrong and pull the confidence targets down.
- Ship the generated eval file too: Python's `random` can differ across versions.
