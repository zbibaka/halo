"""GRPO on Hugging Face Jobs (human-docs/huggingface-jobs.md). Needs `hf auth login` with a token that may run jobs
and write buckets. Every step prints its plan; only `--go` creates, uploads or submits anything (jobs are billed).

python hf_jobs.py upload --adapter <sft checkpoint dir> --items <grpo_items.jsonl> --go
    private bucket <user>/halo-runs: code/ (this folder, data/grpo_items.jsonl) and sft-adapter/
python hf_jobs.py merge --go     fold the SFT LoRA into the base -> bucket sft-merged/ (CPU job)
python hf_jobs.py grpo --go      vLLM rollout server (H200) + GRPO trainer (H200) in one network group
python hf_jobs.py eval --sets gen=<items.jsonl> stress=<items.jsonl> ... --go
    one H200 job: vLLM serves sft-merged + the GRPO LoRA as `tuned`, evaluate.py runs each item file, reports land
    in bucket results/grpo-<name>/; the job exits (stops billing) when the last set is done
python hf_jobs.py merge --merge_from grpo-calib/checkpoint-116 --merge_to grpo1-merged --go
python hf_jobs.py sample --eval_model grpo1-merged --items <questions.jsonl> --label sft-cal-data --go
    8 replies per question -> bucket sft-cal-data/rows.samples.jsonl; build rows locally with make_sft_data.py
python hf_jobs.py sft --items <rows.jsonl> --go     LoRA SFT on sft_cal.yaml -> bucket sft-cal/
python hf_jobs.py status         recent jobs; `hf jobs logs <id>` streams one
"""
import argparse
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, Volume, get_token

HERE = Path(__file__).parent
HALO = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
GROUP = "calib-grpo"
EVAL_FILES = ["evaluate.py", "generator.py", "report_html.py", "scorer.py"]
CODE_FILES = ["calibration_env.py", "scorer.py", "train_grpo.py", "grpo_calib.yaml", "test_calibration_env.py"]


def bucket(api):
    return f"{api.whoami()['name']}/halo-runs"


def upload(api, a):
    if not Path(a.adapter, "adapter_model.safetensors").exists():
        raise SystemExit(f"{a.adapter} holds no adapter_model.safetensors")
    b = bucket(api)
    print(f"create private bucket {b} (if missing); upload code/ {CODE_FILES} + data/grpo_items.jsonl, sft-adapter/")
    if not a.go:
        return
    api.create_bucket(b, private=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "data").mkdir()
        for name in CODE_FILES:
            shutil.copy(HERE / name, tmp)
        shutil.copy(a.items, Path(tmp, "data", "grpo_items.jsonl"))
        api.sync_bucket(tmp, f"hf://buckets/{b}/code", delete=True)
    api.sync_bucket(a.adapter, f"hf://buckets/{b}/sft-adapter", exclude=["scheduler.pt", "optimizer.pt"])


def submit(api, go, **job):
    print(f"\n{job['name']}: {job['flavor']}, {job['image']}\n  $ {' '.join(job['command'])}")
    if go:
        info = api.run_job(secrets={"HF_TOKEN": get_token()}, **job)
        print(f"  submitted {info.id}  {info.url}")


def merge(api, a):
    out = Volume(type="bucket", source=bucket(api), mount_path="/outputs")
    submit(api, a.go, name=f"calib-merge-{a.merge_to}", image=HALO, flavor="cpu-upgrade", timeout="1h", volumes=[out],
           command=["halo", "run", "merge-peft-adapters", "--adapter_dir", f"/outputs/{a.merge_from}",
                    "--output_dir", f"/outputs/{a.merge_to}"])


def grpo(api, a):
    b = bucket(api)
    outputs = Volume(type="bucket", source=b, mount_path="/outputs")
    code = Volume(type="bucket", source=b, mount_path="/code", path="code", read_only=True)
    common = dict(flavor="h200", timeout=a.timeout, network_group=GROUP)
    submit(api, a.go, name="calib-grpo-vllm", image=VLLM, network_aliases=["vllm"], volumes=[outputs],
           env={"VLLM_SERVER_DEV_MODE": "1"}, **common,
           command=["vllm", "serve", "/outputs/sft-merged", "--port", "8000", "--dtype", "auto",
                    "--max-model-len", "8192", "--weight-transfer-config", '{"backend":"nccl"}',
                    "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs",
                    "--enable-prefix-caching"])
    train = ("cd /workspace && export PYTHONPATH=/workspace:/code"
             # check the reward before any GPU hour (skipped if the image has no pytest)
             " && if python -c 'import pytest'; then python -m pytest -q -p no:cacheprovider"
             " /code/test_calibration_env.py || exit 1; fi"
             " && torchrun --nproc_per_node=1 /code/train_grpo.py /code/grpo_calib.yaml"
             ' --rollout_server_url="http://${HF_NETWORK_GROUP_PREFIX}vllm:8000"')
    submit(api, a.go, name="calib-grpo-trainer", image=HALO, volumes=[outputs, code], **common,
           env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "DIST_NCCL_TIMEOUT_MINUTES": "60"},
           command=["bash", "-lc", train])
    print("\nThe server job keeps running (and billing) after training ends: cancel it with `hf jobs cancel <id>`.")


def vllm_job(api, a, name, files, model, runs, code_dir, lora=None):
    """Upload `files` ({name in job: local path}) to bucket <code_dir>/, then one H200 job: vLLM serves `model` (bucket
    folder) as `base`, plus `lora` (folder, rank) as `tuned`; `runs` (shell) go after the server is healthy; the job
    exits, and stops billing, when they are done."""
    b = bucket(api)
    print(f"upload {list(files)} to bucket {code_dir}/")
    if a.go:
        with tempfile.TemporaryDirectory() as tmp:
            for dest, src in files.items():
                shutil.copy(src, Path(tmp, dest))
            api.sync_bucket(tmp, f"hf://buckets/{b}/{code_dir}", delete=True)
    src = model if "/" in model else f"/outputs/{model}"  # "org/name" = a Hub model id (the base model), else bucket
    serve = f"vllm serve {src} --served-model-name base --port 8000 --max-model-len 8192"
    if lora:
        serve += f" --enable-lora --max-lora-rank {lora[1]} --lora-modules tuned=/outputs/{lora[0]}"
    up = "python3 -c 'import urllib.request as u; u.urlopen(\"http://localhost:8000/health\")' 2>/dev/null"
    script = (f"cp -r /code /tmp/code && cd /tmp/code && ({serve} > /tmp/vllm.log 2>&1 &)"
              f" ; for i in $(seq 180); do {up} && break; sleep 5; done"
              f" ; {up} || {{ tail -50 /tmp/vllm.log; exit 1; }} ; {runs} ; pkill -f 'vllm serve' || true")
    out = Volume(type="bucket", source=b, mount_path="/outputs")
    code = Volume(type="bucket", source=b, mount_path="/code", path=code_dir, read_only=True)
    submit(api, a.go, name=name, image=a.vllm_image, flavor="h200", timeout=a.timeout, volumes=[out, code],
           command=["bash", "-lc", script])


def evaluate(api, a):
    sets = dict(s.split("=", 1) for s in a.sets)
    files = {**{n: HERE / n for n in EVAL_FILES}, **{f"{n}.jsonl": path for n, path in sets.items()}}
    runs = " ; ".join(  # write locally, copy whole folders to the bucket mount (no appends on it)
        f"python3 evaluate.py --model {'tuned' if a.eval_adapter else 'base'} --items /code/{n}.jsonl"
        f" --seeds 0,1,2 --k 4 --workers 128 --out /tmp/r/{n}"
        f" ; mkdir -p /outputs/results && cp -r /tmp/r/{n} /outputs/results/{a.label}-{n}" for n in sets)
    vllm_job(api, a, f"calib-eval-{a.label}", files, a.eval_model, runs, "code-eval",
             (a.eval_adapter, a.lora_rank) if a.eval_adapter else None)


def sample(api, a):
    """8 replies per --items question from --eval_model, kept as <out>.samples.jsonl: rows are built locally from them
    (make_sft_data.py --from_samples), so the label balance can be tuned without a GPU."""
    files = {**{n: HERE / n for n in EVAL_FILES + ["make_sft_data.py"]}, "items.jsonl": a.items}
    runs = ("python3 make_sft_data.py --model base --n 0 --item_seed 3000 --extra_items /code/items.jsonl"
            " --samples 8 --workers 128 --keep calibrate --out /tmp/s/rows.jsonl"
            f" ; mkdir -p /outputs/{a.label} && cp /tmp/s/* /outputs/{a.label}/")
    vllm_job(api, a, f"calib-sample-{a.label}", files, a.eval_model, f"mkdir -p /tmp/s ; {runs}", "code-sample")


def sft(api, a):
    """LoRA SFT with Halo on sft_cal.yaml (rows from --items, as data/sft_cal.jsonl); checkpoints in bucket sft-cal/."""
    b = bucket(api)
    print(f"upload sft_cal.yaml + {a.items} to bucket code-sft/")
    if a.go:
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "data").mkdir()
            shutil.copy(HERE / "sft_cal.yaml", tmp)
            shutil.copy(HERE / "sft_trl.py", tmp)
            shutil.copy(a.items, Path(tmp, "data", "sft_cal.jsonl"))
            api.sync_bucket(tmp, f"hf://buckets/{b}/code-sft", delete=True)
    out = Volume(type="bucket", source=b, mount_path="/outputs")
    code = Volume(type="bucket", source=b, mount_path="/code", path="code-sft", read_only=True)
    if a.trl:  # same settings without the Halo image: TRL in the vLLM image (torch + transformers already there)
        image, script = a.vllm_image, ("(python3 -m pip install -q trl peft datasets || uv pip install --system trl peft"
                                       " datasets) && python3 /code/sft_trl.py --model /outputs/grpo1-merged"
                                       " --data /code/data/sft_cal.jsonl --out /tmp/sft-cal"
                                       f" && mkdir -p /outputs/{a.sft_out} && cp -r /tmp/sft-cal/final /outputs/{a.sft_out}/")
    else:
        image, script = HALO, "cd /workspace && python scripts/training/sft.py /code/sft_cal.yaml"
    submit(api, a.go, name="calib-sft-cal", image=image, flavor="h200", timeout=a.timeout, volumes=[out, code],
           command=["bash", "-lc", script])


def status(api, a):
    for job in list(api.list_jobs())[:10]:
        print(job.id, job.status.stage, getattr(job, "name", ""), job.flavor)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=["upload", "merge", "grpo", "eval", "sample", "sft", "status"])
    p.add_argument("--adapter", help="upload: local SFT checkpoint directory")
    p.add_argument("--items", help="upload: grpo_items.jsonl; sample: questions to answer 8 times")
    p.add_argument("--timeout", default="4h", help="grpo: per-job time limit, the cap on what a stuck run costs")
    p.add_argument("--merge_from", default="sft-adapter", help="merge: LoRA folder in the bucket")
    p.add_argument("--merge_to", default="sft-merged", help="merge: output folder in the bucket")
    p.add_argument("--sets", nargs="+", default=[], help="eval: name=items.jsonl, one per test set")
    p.add_argument("--sft_out", default="sft-cal", help="sft --trl: bucket folder for the LoRA (<folder>/final)")
    p.add_argument("--trl", action="store_true", help="sft: train with sft_trl.py in --vllm_image, not Halo")
    p.add_argument("--vllm_image", default=VLLM, help="eval/sample: image with vLLM (vllm/vllm-openai:latest when "
                   "the Halo image cannot be pulled: public.ecr.aws answered 'Data limit exceeded' on 2026-12-11)")
    p.add_argument("--eval_model", default="sft-merged", help="eval/sample: model folder in the bucket to serve, or a Hub id (org/name)")
    p.add_argument("--eval_adapter", default="grpo-calib/checkpoint-116", help="eval: LoRA in bucket")
    p.add_argument("--lora_rank", type=int, default=32, help="eval: lora_r of grpo_calib.yaml")
    p.add_argument("--label", default="grpo", help="eval: results/<label>-<set>/; sample: output folder")
    p.add_argument("--go", action="store_true", help="actually create/upload/submit (billed)")
    a = p.parse_args()
    {"upload": upload, "merge": merge, "grpo": grpo, "eval": evaluate, "sample": sample,
     "sft": sft, "status": status}[a.step](HfApi(), a)


if __name__ == "__main__":
    main()
