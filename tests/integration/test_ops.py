import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from dap.agent.loop import submit_agent_run
from dap.db import repo
from dap.db.models import Event, Feedback, Run
from dap.ops import delete_tester_data, weekly_usage

pytestmark = pytest.mark.integration
SM = async_sessionmaker[AsyncSession]


async def seed(sm: SM) -> None:
    async with sm.begin() as s:
        for owner in ("t01", "t01", "t02"):
            run = await submit_agent_run(s, "secret task text", "mid", tags={"owner": owner})
            await repo.append_event(s, run.id, "llm.call", {"calls": 1, "cost_usd": 0.5})
        await submit_agent_run(s, "operator run", "mid")
        s.add(Feedback(owner="t01", run_id=run.id, message="nice"))
        s.add(Feedback(owner="t02", run_id=run.id, message="hello"))


async def test_delete_tester_data_removes_only_that_tester(sessionmaker: SM) -> None:
    await seed(sessionmaker)
    async with sessionmaker.begin() as s:
        counts = await delete_tester_data(s, "t01")
    assert counts == {"runs": 2, "events": 6, "feedback": 1}
    async with sessionmaker() as s:
        owners = (await s.scalars(select(Run.input["owner"].astext))).all()
        assert sorted(o or "-" for o in owners) == ["-", "t02"]
        assert [f.owner for f in (await s.scalars(select(Feedback))).all()] == ["t02"]
        assert await s.scalar(select(func.count()).select_from(Event)) == 5  # t02 3, op 2


async def test_events_stay_append_only_after_a_deletion(sessionmaker: SM) -> None:
    await seed(sessionmaker)
    async with sessionmaker.begin() as s:
        await delete_tester_data(s, "t01")
    with pytest.raises(DBAPIError, match="append-only"):
        async with sessionmaker.begin() as s:
            await s.execute(Event.__table__.delete())


async def test_weekly_usage_counts_tester_runs_without_ids(sessionmaker: SM) -> None:
    await seed(sessionmaker)
    async with sessionmaker() as s:
        (week,) = await weekly_usage(s, 4)
    assert (week.runs, week.active_testers, week.llm_calls, week.feedback) == (3, 2, 3, 2)
    assert week.list_price_usd == pytest.approx(1.5)
    assert "t01" not in repr(week) and "secret" not in repr(week)
