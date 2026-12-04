"""Halo environment `calibrated_qa`: answer plus stated confidence, rewarded RLCR-style.

objective   = 1 if the answer is right, else 0 (graded by scorer.py, with the confidence line removed first)
calibration = 1 - (confidence - correct)^2, a shaping term; a missing confidence earns 0
Importing this module registers the environment, so training and eval wrappers import it before Halo's scripts.
"""
from halo.environments.episodes.episode_keys import COMPLETED_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.registry import register_environment
from halo.environments.tasks.qa import ExamQAEnvironment

from scorer import SYSTEM_PROMPT, calibration_reward, grade

ENV_TYPE = "calibrated_qa"


class CalibratedQAEnvironment(ExamQAEnvironment):
    """Closed-book exam QA whose grade adds the calibration term to correctness."""

    SHAPING_COMPONENTS = ("calibration",)

    def __init__(self, system_prompt=None, **kwargs):
        super().__init__(system_prompt=system_prompt or SYSTEM_PROMPT, **kwargs)

    def _grade_episode(self, trajectory, context=None):
        expected = trajectory.info.get("expected_answer")
        # The parent owns the no-answer and unfinished cases (an unfinished episode grades 0, with no calibration).
        if expected is None or not trajectory.info.get(COMPLETED_KEY):
            return super()._grade_episode(trajectory, context)
        correct, confidence = grade(trajectory.info.get("final_response") or "", str(expected))
        return EpisodeGrade(float(correct), shaping={"calibration": calibration_reward(confidence, correct)})


register_environment(ENV_TYPE, lambda env_config: CalibratedQAEnvironment(**env_config))
