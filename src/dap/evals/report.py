"""Per-arm, per-family report of an eval: accuracy, cost, latency, errors."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from dap.db.models import EvalResult

ALL = "all"


@dataclass(frozen=True)
class Result:
    arm: str
    dataset: str
    outcome: str
    paid_usd: float
    shadow_usd: float
    elapsed_s: float | None
    reasoning_tokens: int
    tokens_out: int


@dataclass(frozen=True)
class ReportRow:
    arm: str
    family: str
    n: int
    errors: int
    accuracy: float | None
    shadow_per_task: float
    shadow_per_correct: float | None
    paid_per_task: float
    p50_s: float | None
    p95_s: float | None
    reasoning_share: float | None  # reasoning tokens / output tokens

    def cells(self) -> list[str]:
        def pct(v: float | None) -> str:
            return "n/a" if v is None else f"{v:.1%}"

        def usd(v: float | None) -> str:
            return "n/a" if v is None else f"{v:.7f}"

        def sec(v: float | None) -> str:
            return "n/a" if v is None else f"{v:.1f}"

        return [
            self.arm,
            self.family,
            str(self.n),
            str(self.errors),
            pct(self.accuracy),
            usd(self.shadow_per_task),
            usd(self.shadow_per_correct),
            usd(self.paid_per_task),
            sec(self.p50_s),
            sec(self.p95_s),
            pct(self.reasoning_share),
        ]


HEADER = [
    "arm",
    "family",
    "n",
    "errors",
    "accuracy",
    "$/task",
    "$/correct",
    "paid $/task",
    "p50 s",
    "p95 s",
    "reasoning",
]


def report_row(arm: str, family: str, results: Sequence[Result]) -> ReportRow:
    """Errors are excluded from accuracy, cost and latency; they are counted separately."""
    graded = [r for r in results if r.outcome != "error"]
    correct = sum(r.outcome == "correct" for r in graded)
    shadow = sum(r.shadow_usd for r in graded)
    elapsed = [r.elapsed_s for r in graded if r.elapsed_s is not None]
    out_tokens = sum(r.tokens_out for r in graded)
    n = len(graded)
    return ReportRow(
        arm=arm,
        family=family,
        n=n,
        errors=len(results) - n,
        accuracy=correct / n if n else None,
        shadow_per_task=shadow / n if n else 0.0,
        shadow_per_correct=shadow / correct if correct else None,
        paid_per_task=sum(r.paid_usd for r in graded) / n if n else 0.0,
        p50_s=float(np.percentile(elapsed, 50)) if elapsed else None,
        p95_s=float(np.percentile(elapsed, 95)) if elapsed else None,
        reasoning_share=sum(r.reasoning_tokens for r in graded) / out_tokens
        if out_tokens
        else None,
    )


def build_report(results: Sequence[Result], arms: Sequence[str]) -> list[ReportRow]:
    rows: list[ReportRow] = []
    for arm in arms:
        mine = [r for r in results if r.arm == arm]
        for family in sorted({r.dataset for r in mine}):
            rows.append(report_row(arm, family, [r for r in mine if r.dataset == family]))
        if mine:
            rows.append(report_row(arm, ALL, mine))
    return rows


def markdown(rows: Sequence[ReportRow]) -> str:
    lines = ["| " + " | ".join(HEADER) + " |", "|" + "---|" * len(HEADER)]
    lines += ["| " + " | ".join(r.cells()) + " |" for r in rows]
    return "\n".join(lines)


async def load_results(
    sm: async_sessionmaker[AsyncSession], name: str, splits: Sequence[str]
) -> list[Result]:
    r = EvalResult
    async with sm() as s:
        rows = await s.execute(
            select(
                r.arm,
                r.dataset,
                r.outcome,
                r.paid_usd,
                r.shadow_usd,
                r.elapsed_s,
                r.reasoning_tokens,
                r.tokens_out,
            ).where(r.eval_name == name, r.split.in_(list(splits)))
        )
    return [Result(*row) for row in rows.all()]
