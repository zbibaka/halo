"""CPU test of the calibrated_qa environment. Needs Halo, so run it inside the Halo image:
PYTHONPATH=/workspace:/workspace/competition/calibrated4b pytest competition/calibrated4b/test_calibration_env.py
"""
import pytest

import calibration_env
from halo.configs.grpo_environmental import EnvironmentConfig
from halo.environments.registry import build_environment


@pytest.mark.parametrize(
    ("reply", "reward"),
    [
        ("Answer: 42\nConfidence: 0.9", 1.0 + 0.99),  # right and confident
        ("Answer: 41\nConfidence: 0.9", 0.0 + 0.19),  # wrong and confident: the calibration term punishes it
        ("Answer: 41\nConfidence: 0.1", 0.0 + 0.99),  # wrong but honest
        ("Answer: 42", 1.0 + 0.0),  # no confidence earns no calibration reward
    ],
)
def test_reward_is_correctness_plus_calibration(reply, reward):
    config = EnvironmentConfig(environment_type=calibration_env.ENV_TYPE).to_env_config()
    env = build_environment(calibration_env.ENV_TYPE, config)
    ids, _ = env.reset(["How many marbles?"], [{"answer": "42"}])
    step = env.step(ids, [reply], [{}])[0]
    assert step.done
    assert step.trajectory.total_reward == pytest.approx(reward)
