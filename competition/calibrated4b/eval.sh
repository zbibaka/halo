#!/usr/bin/env bash
# Score one model on the three eval sets (generated, real = SQuAD 2.0 dev + GSM8K test, stress), 500 items each,
# 3 sampling seeds, temperature 0.7. One GPU, an image with vLLM (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0),
# from the repository root:
#   bash competition/calibrated4b/eval.sh Qwen/Qwen3-4B-Instruct-2507 results/base
#   bash competition/calibrated4b/eval.sh zbibaka/qwen3-4b-calibrated results/ours
# Each set's report (accuracy, Brier, AUROC, ECE, wrong-but-90%-sure) lands in <out>/<set>/analysis.json.
set -euo pipefail
MODEL=$1
OUT=$(realpath -m "${2:-results/$(basename "$MODEL")}")
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=${EVAL_DATA:-/tmp/calibrated4b-eval}

python3 -c "from huggingface_hub import snapshot_download as d; d('zbibaka/qwen3-4b-calibrated-eval', repo_type='dataset', local_dir='$DATA')"
vllm serve "$MODEL" --served-model-name base --port 8000 --max-model-len 8192 > /tmp/vllm.log 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
up() { python3 -c 'import urllib.request as u; u.urlopen("http://localhost:8000/health")' 2>/dev/null; }
for _ in $(seq 180); do up && break; sleep 5; done
up || { tail -50 /tmp/vllm.log; exit 1; }

cd "$HERE"
for set in gen real stress; do
  python3 evaluate.py --model base --items "$DATA/$set.jsonl" --seeds 0,1,2 --k 4 --workers 128 --out "$OUT/$set"
  python3 analyze.py "$OUT/$set"
done
