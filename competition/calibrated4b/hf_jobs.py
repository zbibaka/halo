"""GRPO on Hugging Face Jobs (human-docs/huggingface-jobs.md). Needs `hf auth login` with a token that may run jobs
and write buckets. Every step prints its plan; only `--go` creates, uploads or submits anything (jobs are billed).

python hf_jobs.py upload --adapter <sft checkpoint dir> --items <grpo_items.jsonl> --go
    private bucket <user>/halo-runs: code/ (this folder, data/grpo_items.jsonl) and sft-adapter/
python hf_jobs.py merge --go     fold the SFT LoRA into the base -> bucket sft-merged/ (CPU job)
python hf_jobs.py grpo --go      vLLM rollout server (H200) + GRPO trainer (H200) in one network group
python hf_jobs.py eval --sets gen=<items.jsonl> stress=<items.jsonl> ... --go
    one H200 job: vLLM serves sft-merged + the GRPO LoRA as `tuned`, evaluate.py runs each item file, reports land
    in bucket results/grpo-<name>/; the job exits (stops billing) when the last set is done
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
    submit(api, a.go, name="calib-merge-sft", image=HALO, flavor="cpu-upgrade", timeout="1h", volumes=[out],
           command=["halo", "run", "merge-peft-adapters", "--adapter_dir", "/outputs/sft-adapter",
                    "--output_dir", "/outputs/sft-merged"])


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


def evaluate(api, a):
    b, sets = bucket(api), dict(s.split("=", 1) for s in a.sets)
    print(f"upload {EVAL_FILES} + {list(sets)} items to bucket code-eval/")
    if a.go:
        with tempfile.TemporaryDirectory() as tmp:
            for name in EVAL_FILES:
                shutil.copy(HERE / name, tmp)
            for name, path in sets.items():
                shutil.copy(path, Path(tmp, f"{name}.jsonl"))
            api.sync_bucket(tmp, f"hf://buckets/{b}/code-eval", delete=True)
    serve = (f"vllm serve /outputs/sft-merged --served-model-name base --port 8000 --max-model-len 8192"
             f" --enable-lora --max-lora-rank {a.lora_rank} --lora-modules tuned=/outputs/{a.eval_adapter}")
    runs = " ; ".join(  # write locally, copy whole folders to the bucket mount (no appends on it)
        f"python3 evaluate.py --model tuned --items /code/{n}.jsonl --seeds 0,1,2 --k 4 --workers 128"
        f" --out /tmp/r/{n} ; mkdir -p /outputs/results && cp -r /tmp/r/{n} /outputs/results/{a.label}-{n}"
        for n in sets)
    up = "python3 -c 'import urllib.request as u; u.urlopen(\"http://localhost:8000/health\")' 2>/dev/null"
    script = (f"cp -r /code /tmp/code && cd /tmp/code && ({serve} > /tmp/vllm.log 2>&1 &)"
              f" ; for i in $(seq 180); do {up} && break; sleep 5; done"
              f" ; {up} || {{ tail -50 /tmp/vllm.log; exit 1; }} ; {runs} ; pkill -f 'vllm serve' || true")
    out = Volume(type="bucket", source=b, mount_path="/outputs")
    code = Volume(type="bucket", source=b, mount_path="/code", path="code-eval", read_only=True)
    submit(api, a.go, name=f"calib-eval-{a.label}", image=VLLM, flavor="h200", timeout=a.timeout,
           volumes=[out, code], command=["bash", "-lc", script])


def status(api, a):
    for job in list(api.list_jobs())[:10]:
        print(job.id, job.status.stage, getattr(job, "name", ""), job.flavor)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=["upload", "merge", "grpo", "eval", "status"])
    p.add_argument("--adapter", help="upload: local SFT checkpoint directory")
    p.add_argument("--items", help="upload: grpo_items.jsonl")
    p.add_argument("--timeout", default="4h", help="grpo: per-job time limit, the cap on what a stuck run costs")
    p.add_argument("--sets", nargs="+", default=[], help="eval: name=items.jsonl, one per test set")
    p.add_argument("--eval_adapter", default="grpo-calib/checkpoint-116", help="eval: LoRA in bucket")
    p.add_argument("--lora_rank", type=int, default=32, help="eval: lora_r of grpo_calib.yaml")
    p.add_argument("--label", default="grpo", help="eval: results/<label>-<set>/")
    p.add_argument("--go", action="store_true", help="actually create/upload/submit (billed)")
    a = p.parse_args()
    {"upload": upload, "merge": merge, "grpo": grpo, "eval": evaluate, "status": status}[a.step](HfApi(), a)


if __name__ == "__main__":
    main()
