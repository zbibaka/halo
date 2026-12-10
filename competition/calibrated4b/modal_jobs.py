"""Modal jobs for calibrated4b, one H100 each, results on the Modal Volume `halo-runs`. In order:

modal run modal_jobs.py::run_eval --label base                 # base model score -> results/base
modal run modal_jobs.py::make_sft_data                         # SFT rows -> data/sft_train.jsonl
modal run modal_jobs.py::train_sft                             # LoRA -> checkpoints/sft-lora/checkpoint-*
modal run modal_jobs.py::run_eval --label sft --adapter checkpoints/sft-lora/checkpoint-<N>
modal volume get halo-runs results ./results                   # download the reports
"""
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import modal

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
GPU = "H100"
ROOT = "/mnt/halo"  # the Volume's mount point
CODE = "/opt/calibrated4b"
LORA_RANK = 64  # the lora_r of sft_lora.yaml: vLLM must be told the adapter's rank
SERVER_START_TIMEOUT = 1800  # seconds; the first start downloads the model

app = modal.App("calibrated4b")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
_caches = {"HF_HOME": f"{ROOT}/hf", "HF_DATASETS_CACHE": f"{ROOT}/hf/datasets", "TMPDIR": f"{ROOT}/tmp"}
_code = Path(__file__).parent

# Halo's own vLLM image. Modal must be installed into it, or Modal's startup fails on `grpclib`
# (human-docs/modal.md, "Serving with vLLM"); the development routes are only for RL weight sync.
vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    # The image has python3 but no `python`, and Modal finds the Image's Python through `python`.
    .run_commands("ln -sf /usr/bin/python3 /usr/local/bin/python",
                  f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"VLLM_SERVER_DEV_MODE": "0", **_caches})
    .add_local_dir(_code, CODE, ignore=["__pycache__"])
)
halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env({"PYTHONPATH": "/workspace", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
          "HALO_DATA_ROOT": ROOT, **_caches})
    .add_local_dir(_code, CODE, ignore=["__pycache__"])
)


def _make_dirs():
    for sub in ("hf/datasets", "tmp", "data", "results", "checkpoints"):
        Path(ROOT, sub).mkdir(parents=True, exist_ok=True)


@contextmanager
def _vllm(adapter=None):
    """A local vLLM server: the base model as `base`, and with `adapter` (a path on the Volume) the LoRA as `tuned`."""
    command = ["vllm", "serve", BASE_MODEL, "--served-model-name", "base", "--port", "8000", "--max-model-len", "8192"]
    if adapter:
        command += ["--enable-lora", "--max-lora-rank", str(LORA_RANK), "--lora-modules", f"tuned={ROOT}/{adapter}"]
    server = subprocess.Popen(command)
    try:
        deadline = time.time() + SERVER_START_TIMEOUT
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"vllm serve exited with code {server.returncode} before it was ready")
            try:
                with urllib.request.urlopen("http://localhost:8000/health", timeout=5) as response:
                    if response.status == 200:
                        break
            except OSError:  # refused until the model has loaded
                pass
            if time.time() > deadline:
                raise TimeoutError(f"vllm serve was not healthy after {SERVER_START_TIMEOUT} s")
            time.sleep(5)
        yield
    finally:
        server.terminate()
        server.wait()


def _run(script, *args):
    subprocess.run(["python3", script, *map(str, args)], cwd=CODE, check=True)


@app.function(image=vllm_image, gpu=GPU, volumes={ROOT: volume}, timeout=4 * 3600)
def run_eval(label: str = "base", adapter: str = "", n: int = 500, seeds: str = "0,1,2", k: int = 4, items: str = ""):
    """Score the base model, or the LoRA at `adapter`, on generated items or on `items` (a file on the Volume, e.g.
    data/transfer_items.jsonl); the report lands in results/<label>."""
    _make_dirs()
    source = ["--items", f"{ROOT}/{items}"] if items else ["--n", n, "--item_seed", 0]
    with _vllm(adapter or None):
        _run("evaluate.py", "--model", "tuned" if adapter else "base", *source,
             "--seeds", seeds, "--k", k, "--workers", 128, "--out", f"{ROOT}/results/{label}")
    volume.commit()


@app.function(image=vllm_image, gpu=GPU, volumes={ROOT: volume}, timeout=6 * 3600)
def make_sft_data(n: int = 4000, samples: int = 8, extra: str = "", out: str = "data/sft_train.jsonl"):
    """Sample the base model on training items (plus `extra`, a real-items file on the Volume); rows land in `out`."""
    eval_items = Path(ROOT, "results/base/items.jsonl")
    if not eval_items.exists():
        raise SystemExit("Run `run_eval --label base` first: its items.jsonl is the eval set the SFT data must avoid.")
    _make_dirs()
    tests = [eval_items] + [p for p in (Path(ROOT, "data/transfer_items.jsonl"),) if p.exists()]
    with _vllm():
        _run("make_sft_data.py", "--model", "base", "--n", n, "--samples", samples, "--exclude", *tests,
             *(["--extra_items", f"{ROOT}/{extra}"] if extra else []), "--workers", 128, "--out", f"{ROOT}/{out}")
    volume.commit()


@app.function(image=halo_image, gpu=GPU, volumes={ROOT: volume}, timeout=6 * 3600)
def train_sft():
    """LoRA SFT with Halo on sft_lora.yaml; checkpoints land in checkpoints/sft-lora."""
    if not Path(ROOT, "data/sft_train.jsonl").exists():
        raise SystemExit("Run `make_sft_data` first.")
    _make_dirs()
    try:
        subprocess.run(["python", "scripts/training/sft.py", f"{CODE}/sft_lora.yaml"], cwd="/workspace", check=True)
    finally:
        volume.commit()
    print("checkpoints:", sorted(p.name for p in Path(ROOT, "checkpoints/sft-lora").glob("checkpoint-*")))
