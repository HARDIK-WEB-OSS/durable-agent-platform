"""Non-learning baselines: one fixed arm, uniform random, and a per-family rule."""

import numpy as np
from numpy.typing import NDArray

from dap.router.data import ARMS, RouterData
from dap.router.scoring import RewardSpec

Choices = NDArray[np.int64]


def always(data: RouterData, arm: str) -> Choices:
    return np.full(len(data), ARMS.index(arm), dtype=np.int64)


def uniform(data: RouterData, rng: np.random.Generator) -> Choices:
    return rng.integers(len(ARMS), size=len(data)).astype(np.int64)


def family_rule(train: RouterData, spec: RewardSpec) -> dict[str, str]:
    """For each family, the arm with the best mean reward on train. Fixed before validation."""
    rewards = spec.rewards(train.scores, train.costs)
    return {
        str(f): ARMS[int(np.argmax(rewards[train.families == f].mean(axis=0)))]
        for f in sorted(set(train.families.tolist()))
    }


def apply_rule(rule: dict[str, str], data: RouterData, fallback: str = "strong") -> Choices:
    return np.array([ARMS.index(rule.get(str(f), fallback)) for f in data.families], dtype=np.int64)
