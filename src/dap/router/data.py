"""Full-information routing data: every arm's graded outcome and cost on every task.

Rows come from eval_results. A task is usable only when every arm has a graded (non-error)
result, so every policy is scored on the same tasks.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from dap.db.models import EvalResult
from dap.evals.split import SplitTask, load_split_tasks

ARMS: tuple[str, ...] = ("cheap", "mid", "strong")
FAMILIES: tuple[str, ...] = ("gsm8k", "mbpp", "spider")


@dataclass(frozen=True)
class ResultRow:
    task_id: str
    arm: str
    outcome: str
    cost_usd: float
    elapsed_s: float | None


@dataclass(frozen=True)
class RouterData:
    task_ids: list[str]
    families: NDArray[np.str_]
    splits: NDArray[np.str_]
    prompts: list[str]
    scores: NDArray[np.float64]  # (n, arms): 1 correct, 0 incorrect
    costs: NDArray[np.float64]  # (n, arms): USD per task (shadow price for local arms)

    def subset(self, mask: NDArray[np.bool_]) -> "RouterData":
        idx = np.flatnonzero(mask)
        return RouterData(
            task_ids=[self.task_ids[i] for i in idx],
            families=self.families[idx],
            splits=self.splits[idx],
            prompts=[self.prompts[i] for i in idx],
            scores=self.scores[idx],
            costs=self.costs[idx],
        )

    def split(self, name: str) -> "RouterData":
        return self.subset(self.splits == name)

    def __len__(self) -> int:
        return len(self.task_ids)


def build_data(
    tasks: Sequence[SplitTask], rows: Sequence[ResultRow], arms: Sequence[str] = ARMS
) -> tuple[RouterData, list[str]]:
    """Return the usable tasks and the ids dropped for a missing or errored arm."""
    graded = {(r.task_id, r.arm): r for r in rows if r.outcome != "error"}
    kept: list[SplitTask] = []
    dropped: list[str] = []
    for t in tasks:
        if all((t.task.id, a) in graded for a in arms):
            kept.append(t)
        else:
            dropped.append(t.task.id)
    scores = np.array(
        [[float(graded[(t.task.id, a)].outcome == "correct") for a in arms] for t in kept]
    ).reshape(len(kept), len(arms))
    costs = np.array([[graded[(t.task.id, a)].cost_usd for a in arms] for t in kept]).reshape(
        len(kept), len(arms)
    )
    data = RouterData(
        task_ids=[t.task.id for t in kept],
        families=np.array([t.task.dataset for t in kept], dtype=np.str_),
        splits=np.array([t.split for t in kept], dtype=np.str_),
        prompts=[t.task.prompt for t in kept],
        scores=scores,
        costs=costs,
    )
    return data, dropped


async def load_rows(sm: async_sessionmaker[AsyncSession], eval_name: str) -> list[ResultRow]:
    r = EvalResult
    async with sm() as s:
        result = await s.execute(
            select(r.task_id, r.arm, r.outcome, r.shadow_usd, r.elapsed_s).where(
                r.eval_name == eval_name
            )
        )
    return [ResultRow(*row) for row in result.all()]


async def load_data(
    sm: async_sessionmaker[AsyncSession],
    eval_name: str,
    raw_dir: Path,
    sql_dir: Path,
    splits: Sequence[str] = ("train", "val"),
) -> tuple[RouterData, list[str]]:
    tasks = [t for t in load_split_tasks(raw_dir, sql_dir) if t.split in splits]
    return build_data(tasks, await load_rows(sm, eval_name))
