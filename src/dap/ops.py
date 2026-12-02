"""Operator tasks for the beta: delete one tester's data, weekly usage numbers.

Used by scripts/delete_tester_data.py and scripts/report_usage.py.
"""

import uuid
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import Select, delete, func, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from dap.db.models import (
    DemoSideEffect,
    EvalResult,
    Event,
    Feedback,
    IdempotencyKey,
    RouterDecision,
    Run,
    Step,
    StepAttempt,
)

OWNER = Run.input["owner"].astext


def runs_of(owner: str) -> Select[uuid.UUID]:
    return select(Run.id).where(owner == OWNER)


async def tester_data_counts(session: AsyncSession, owner: str) -> dict[str, int]:
    runs = runs_of(owner).scalar_subquery()
    return {
        "runs": await count(session, select(func.count()).where(Run.id.in_(runs))),
        "events": await count(session, select(func.count()).where(Event.run_id.in_(runs))),
        "feedback": await count(session, select(func.count()).where(Feedback.owner == owner)),
    }


async def count(session: AsyncSession, stmt: Select[int]) -> int:
    return int(await session.scalar(stmt) or 0)


async def delete_tester_data(session: AsyncSession, owner: str) -> dict[str, int]:
    """Delete every row stored for one tester id, in one transaction (caller commits).

    The events table is append-only by trigger; the trigger is switched off only inside this
    transaction (DDL is transactional in Postgres) and needs the table owner, which is the
    app's own database user. Other sessions wait on the table lock, they never see it off.
    """
    counts = await tester_data_counts(session, owner)
    runs = runs_of(owner).scalar_subquery()
    steps = select(Step.id).where(Step.run_id.in_(runs)).scalar_subquery()
    await session.execute(delete(Feedback).where(Feedback.owner == owner))
    await session.execute(update(Feedback).where(Feedback.run_id.in_(runs)).values(run_id=None))
    await session.execute(delete(IdempotencyKey).where(IdempotencyKey.step_id.in_(steps)))
    await session.execute(delete(StepAttempt).where(StepAttempt.step_id.in_(steps)))
    await session.execute(delete(RouterDecision).where(RouterDecision.run_id.in_(runs)))
    await session.execute(delete(DemoSideEffect).where(DemoSideEffect.run_id.in_(runs)))
    await session.execute(delete(EvalResult).where(EvalResult.run_id.in_(runs)))
    await session.execute(text("ALTER TABLE events DISABLE TRIGGER events_append_only"))
    await session.execute(delete(Event).where(Event.run_id.in_(runs)))
    await session.execute(text("ALTER TABLE events ENABLE TRIGGER events_append_only"))
    await session.execute(delete(Step).where(Step.run_id.in_(runs)))
    await session.execute(delete(Run).where(owner == OWNER))
    return counts


@dataclass(frozen=True)
class WeekUsage:
    week: datetime  # Monday 00:00 UTC
    runs: int
    succeeded: int
    failed: int
    active_testers: int
    llm_calls: int
    list_price_usd: float
    feedback: int


WEEKLY_USAGE_SQL = """
WITH tester_runs AS (
    SELECT id, status, input->>'owner' AS owner,
           date_trunc('week', created_at AT TIME ZONE 'UTC') AS week
    FROM runs
    WHERE input ? 'owner'
      AND created_at >= (date_trunc('week', now() AT TIME ZONE 'UTC')
                         - make_interval(weeks => :weeks - 1)) AT TIME ZONE 'UTC'
),
llm AS (
    SELECT r.week,
           sum((e.payload->>'calls')::float) AS calls,
           sum((e.payload->>'cost_usd')::float) AS cost
    FROM events e JOIN tester_runs r ON r.id = e.run_id
    WHERE e.type = 'llm.call'
    GROUP BY r.week
),
fb AS (
    SELECT date_trunc('week', created_at AT TIME ZONE 'UTC') AS week, count(*) AS n
    FROM feedback WHERE owner IS NOT NULL GROUP BY 1
)
SELECT r.week,
       count(*) AS runs,
       count(*) FILTER (WHERE r.status = 'succeeded') AS succeeded,
       count(*) FILTER (WHERE r.status = 'failed') AS failed,
       count(DISTINCT r.owner) AS active_testers,
       coalesce(max(llm.calls), 0) AS llm_calls,
       coalesce(max(llm.cost), 0) AS cost,
       coalesce(max(fb.n), 0) AS feedback
FROM tester_runs r
LEFT JOIN llm ON llm.week = r.week
LEFT JOIN fb ON fb.week = r.week
GROUP BY r.week
ORDER BY r.week
"""


async def weekly_usage(session: AsyncSession, weeks: int) -> list[WeekUsage]:
    """Counts only: no task text, no answers, no tester ids. Tester runs only (operator and
    eval runs have no owner and are left out)."""
    rows = await session.execute(text(WEEKLY_USAGE_SQL), {"weeks": weeks})
    return [
        WeekUsage(w, int(n), int(ok), int(bad), int(t), int(c), float(usd), int(fb))
        for w, n, ok, bad, t, c, usd, fb in rows.all()
    ]
