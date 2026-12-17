import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response, status
from sqlalchemy import Float, cast, func, literal_column, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.sql.expression import ColumnClause

from dap.agent.loop import submit_agent_run
from dap.agent.tools import UnknownToolError
from dap.api.auth import Caller, CallerDep
from dap.api.schemas import (
    ArmOut,
    EventOut,
    FeedbackCreate,
    FeedbackOut,
    Health,
    Options,
    RunCreate,
    RunOut,
)
from dap.config import Settings
from dap.db import repo
from dap.db.models import Event, Feedback, Run, Step
from dap.observability.metrics import render, snapshot
from dap.states import RunStatus, StepStatus

router = APIRouter()  # /runs, /feedback: need a token unless no token is configured (dev)
ops = APIRouter()  # /health, /metrics: always open
IDEMPOTENCY_FIELD = "idempotency_key"
OWNER_FIELD = "owner"  # pseudonymous tester id from API_TOKENS; absent for operator runs
QUOTA_LOCK = "dap-run-quota"
START_OF_UTC_DAY: ColumnClause[Any] = literal_column(
    "date_trunc('day', now() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC'"
)


def sessions(request: Request) -> async_sessionmaker[AsyncSession]:
    sm: async_sessionmaker[AsyncSession] = request.app.state.sessionmaker
    return sm


SM = Annotated[async_sessionmaker[AsyncSession], Depends(sessions)]


async def run_out(session: AsyncSession, run: Run) -> RunOut:
    p = Event.payload
    calls, paid, shadow = (
        await session.execute(
            select(
                func.coalesce(func.sum(cast(p["calls"].astext, Float)), 0),
                func.coalesce(func.sum(cast(p["cost_usd"].astext, Float)), 0.0),
                func.coalesce(func.sum(cast(p["shadow_cost_usd"].astext, Float)), 0.0),
            ).where(Event.run_id == run.id, Event.type == "llm.call")
        )
    ).one()
    return RunOut(
        id=run.id,
        status=run.status.value,
        arm=(run.result or {}).get("arm") or run.input.get("arm"),
        result=run.result,
        error=run.error,
        created_at=run.created_at,
        updated_at=run.updated_at,
        llm_calls=int(calls),
        cost_usd=float(paid),
        shadow_cost_usd=float(shadow),
    )


async def get_or_404(session: AsyncSession, run_id: uuid.UUID, caller: Caller) -> Run:
    """A tester's view: another tester's run is reported as not found, not as forbidden."""
    run = await repo.get_run(session, run_id)
    if run is None or not (caller.operator or run.input.get(OWNER_FIELD) == caller.owner):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "run not found")
    return run


async def check_quota(session: AsyncSession, settings: Settings, caller: Caller) -> None:
    """Daily caps on new runs (UTC day). Serialised with an advisory lock so concurrent
    submissions cannot both take the last slot. Operator runs count toward the total only."""
    per_tester, total = settings.runs_per_tester_per_day, settings.runs_per_day_total
    if per_tester is None and total is None:
        return
    await session.execute(text("SELECT pg_advisory_xact_lock(hashtext(:k))"), {"k": QUOTA_LOCK})
    today = Run.created_at >= START_OF_UTC_DAY
    if total is not None:
        used = await session.scalar(select(func.count()).select_from(Run).where(today))
        if (used or 0) >= total:
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                "the beta's daily run limit is used up; try again after 00:00 UTC",
            )
    if per_tester is not None and caller.owner is not None:
        mine = await session.scalar(
            select(func.count())
            .select_from(Run)
            .where(today, Run.input[OWNER_FIELD].astext == caller.owner)
        )
        if (mine or 0) >= per_tester:
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                f"you have used your {per_tester} runs for today; try again after 00:00 UTC",
            )


def check_arm(request: Request, body: RunCreate) -> None:
    allowed: set[str] = request.app.state.arms
    if body.arm not in allowed:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            f"arm {body.arm!r} is not available here; choose from {sorted(allowed)}",
        )
    disabled = set(body.tools or ()) & request.app.state.disabled_tools
    if disabled:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            f"tools disabled on this host: {sorted(disabled)}",
        )
    limit = request.app.state.settings.agent_max_steps
    if body.max_turns is not None and body.max_turns > limit:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, f"max_turns must be at most {limit}"
        )


@router.get("/options")
async def get_options(request: Request, caller: CallerDep) -> Options:
    """What this caller can choose from. Also a way to check a token without using up a run."""
    cap = request.app.state.settings.runs_per_tester_per_day
    return Options(
        arms=[ArmOut(name=n, model=m) for n, m in request.app.state.arm_models.items()],
        runs_per_day=None if caller.operator else cap,
    )


@router.post("/runs", status_code=status.HTTP_201_CREATED)
async def create_run(
    body: RunCreate,
    request: Request,
    response: Response,
    sm: SM,
    caller: CallerDep,
    idempotency_key: Annotated[str | None, Header(max_length=200)] = None,
) -> RunOut:
    """Submit a run. The same Idempotency-Key always returns the run it first created. Keys
    are per tester: two testers using the same key never see each other's runs."""
    check_arm(request, body)
    async with sm.begin() as session:
        if idempotency_key is not None:
            await session.execute(
                text("SELECT pg_advisory_xact_lock(hashtext(:k))"),
                {"k": f"{caller.owner}:{idempotency_key}"},
            )
            owner = Run.input[OWNER_FIELD].astext
            existing = await session.scalar(
                select(Run).where(
                    Run.input[IDEMPOTENCY_FIELD].astext == idempotency_key,
                    owner.is_(None) if caller.owner is None else owner == caller.owner,
                )
            )
            if existing is not None:
                response.status_code = status.HTTP_200_OK
                return await run_out(session, existing)
        await check_quota(session, request.app.state.settings, caller)
        tags: dict[str, Any] = {"source": "api"}
        if caller.owner is not None:
            tags[OWNER_FIELD] = caller.owner
        if idempotency_key is not None:
            tags[IDEMPOTENCY_FIELD] = idempotency_key
        try:
            run = await submit_agent_run(
                session,
                body.task,
                body.arm,
                tools=body.tools,
                sql_db=body.sql_db,
                budget_usd=body.budget_usd,
                max_turns=body.max_turns,
                tags=tags,
            )
        except UnknownToolError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        return await run_out(session, run)


@router.get("/runs/{run_id}")
async def get_run(run_id: uuid.UUID, sm: SM, caller: CallerDep) -> RunOut:
    async with sm() as session:
        return await run_out(session, await get_or_404(session, run_id, caller))


@router.get("/runs/{run_id}/events")
async def get_events(run_id: uuid.UUID, sm: SM, caller: CallerDep) -> list[EventOut]:
    async with sm() as session:
        await get_or_404(session, run_id, caller)
        events = await repo.list_events(session, run_id)
    return [
        EventOut(
            id=e.id, type=e.type, step_id=e.step_id, payload=e.payload, created_at=e.created_at
        )
        for e in events
    ]


@router.post("/runs/{run_id}/cancel")
async def cancel_run(run_id: uuid.UUID, sm: SM, caller: CallerDep) -> RunOut:
    """Cancel a pending or running run. A step already executing finishes, but no new step
    of the run is claimed after this commits."""
    async with sm.begin() as session:
        run = await get_or_404(session, run_id, caller)
        if run.status not in (RunStatus.PENDING, RunStatus.RUNNING):
            raise HTTPException(status.HTTP_409_CONFLICT, f"run is already {run.status.value}")
        cancelled = await repo.try_transition_run(session, run_id, RunStatus.CANCELLED)
        if cancelled is None:
            raise HTTPException(status.HTTP_409_CONFLICT, "run finished while cancelling")
        await session.execute(
            update(Step)
            .where(Step.run_id == run_id, Step.status == StepStatus.PENDING)
            .values(status=StepStatus.CANCELLED, updated_at=func.now())
        )
        return await run_out(session, cancelled)


@router.post("/feedback", status_code=status.HTTP_201_CREATED)
async def send_feedback(body: FeedbackCreate, sm: SM, caller: CallerDep) -> FeedbackOut:
    """Tell the maintainer what worked, what broke, or what was confusing."""
    async with sm.begin() as session:
        if body.run_id is not None:
            await get_or_404(session, body.run_id, caller)
        item = Feedback(owner=caller.owner, run_id=body.run_id, message=body.message)
        session.add(item)
        await session.flush()
        await session.refresh(item)
        return FeedbackOut(id=item.id, created_at=item.created_at)


@ops.get("/health")
async def health(sm: SM) -> Health:
    try:
        async with sm() as session:
            await session.execute(text("SELECT 1"))
    except Exception as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "database unavailable") from exc
    return Health(status="ok", database="ok")


@ops.get("/metrics")
async def metrics(sm: SM) -> Response:
    async with sm() as session:
        data = await snapshot(session)
    return Response(render(data), media_type="text/plain; version=0.0.4")
