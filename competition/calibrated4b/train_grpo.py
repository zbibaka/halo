"""Halo's environment GRPO script with `calibrated_qa` registered. Run inside the Halo image, from /workspace:

PYTHONPATH=/workspace:/workspace/competition/calibrated4b torchrun --nproc_per_node=N competition/calibrated4b/train_grpo.py <config.yaml>
"""
import calibration_env  # noqa: F401  (registers calibrated_qa)
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
