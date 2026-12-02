"""Reward and full-information scoring of routing decisions.

reward = grader score - lambda * cost / cost_ref

cost_ref is the always-strong arm's mean cost per task on the training split, so lambda reads as
"how many points of accuracy one always-strong task's cost is worth". Local arms are priced with
the modeled shadow price, and the strong arm with its listed price (see pricing.py).
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from dap.router.data import ARMS, RouterData

LAMBDAS: tuple[float, ...] = (0.1, 0.3, 1.0)
STRONG = ARMS.index("strong")


@dataclass(frozen=True)
class RewardSpec:
    lam: float
    cost_ref: float

    def rewards(
        self, scores: NDArray[np.float64], costs: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return scores - self.lam * costs / self.cost_ref


def reward_spec(train: RouterData, lam: float) -> RewardSpec:
    cost_ref = float(train.costs[:, STRONG].mean())
    if cost_ref <= 0:
        raise ValueError("strong arm has no cost on train; cannot normalize")
    return RewardSpec(lam, cost_ref)


@dataclass(frozen=True)
class PolicyResult:
    name: str
    accuracy: float
    cost_per_task: float
    cost_per_correct: float | None
    reward: float
    arm_share: tuple[float, ...]  # fraction of tasks sent to each arm, in ARMS order

    def row(self) -> dict[str, object]:
        out: dict[str, object] = {
            "policy": self.name,
            "accuracy": round(self.accuracy, 4),
            "cost_per_task_usd": self.cost_per_task,
            "cost_per_correct_usd": self.cost_per_correct,
            "reward": round(self.reward, 4),
        }
        out.update(
            {f"pct_{a}": round(100 * s, 1) for a, s in zip(ARMS, self.arm_share, strict=True)}
        )
        return out


def score_choices(
    name: str, data: RouterData, choices: NDArray[np.int64], spec: RewardSpec
) -> PolicyResult:
    idx = np.arange(len(data))
    scores = data.scores[idx, choices]
    costs = data.costs[idx, choices]
    correct = scores.sum()
    return PolicyResult(
        name=name,
        accuracy=float(scores.mean()),
        cost_per_task=float(costs.mean()),
        cost_per_correct=float(costs.sum() / correct) if correct else None,
        reward=float(spec.rewards(scores, costs).mean()),
        arm_share=tuple(float(np.mean(choices == a)) for a in range(len(ARMS))),
    )
