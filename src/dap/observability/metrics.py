"""Prometheus metrics, read from the database at scrape time.

The database is the source of truth for every worker, so counting there gives one consistent
view across processes, with no per-process counters to aggregate or lose on restart.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from prometheus_client import CollectorRegistry, generate_latest
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily, Metric
from prometheus_client.registry import Collector
from sqlalchemy import Float, cast, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from dap.db.models import Event, RouterDecision, Run, Step

LLM_CALL = "llm.call"


@dataclass(frozen=True)
class Snapshot:
    runs_by_status: dict[str, int]
    step_retries: int
    llm: list[tuple[str, int, float, float]]  # arm, calls, paid usd, shadow usd
    router: list[tuple[str, str, int]]  # policy, arm, decisions


async def snapshot(session: AsyncSession) -> Snapshot:
    runs = await session.execute(select(Run.status, func.count()).group_by(Run.status))
    retries = await session.scalar(
        select(func.coalesce(func.sum(Step.attempts - 1), 0)).where(Step.attempts > 1)
    )
    p = Event.payload
    llm = await session.execute(
        select(
            p["arm"].astext,
            func.coalesce(func.sum(cast(p["calls"].astext, Float)), 0),
            func.coalesce(func.sum(cast(p["cost_usd"].astext, Float)), 0.0),
            func.coalesce(func.sum(cast(p["shadow_cost_usd"].astext, Float)), 0.0),
        )
        .where(Event.type == LLM_CALL)
        .group_by(text("1"))
    )
    router = await session.execute(
        select(RouterDecision.policy, RouterDecision.arm, func.count()).group_by(
            RouterDecision.policy, RouterDecision.arm
        )
    )
    return Snapshot(
        runs_by_status={str(getattr(s, "value", s)): int(n) for s, n in runs.all()},
        step_retries=int(retries or 0),
        llm=[(arm or "unknown", int(c), float(paid), float(sh)) for arm, c, paid, sh in llm.all()],
        router=[(policy, arm, int(n)) for policy, arm, n in router.all()],
    )


@dataclass(frozen=True, eq=False)  # registries hash collectors by identity
class SnapshotCollector(Collector):
    data: Snapshot

    def collect(self) -> Iterable[Metric]:
        return list(self.metrics())

    def metrics(self) -> Iterator[Metric]:
        runs = GaugeMetricFamily("dap_runs", "Runs by status", labels=["status"])
        for status, n in sorted(self.data.runs_by_status.items()):
            runs.add_metric([status], n)
        yield runs
        yield CounterMetricFamily(
            "dap_step_retries", "Step attempts beyond the first", value=self.data.step_retries
        )
        calls = CounterMetricFamily("dap_llm_calls", "LLM requests sent", labels=["arm"])
        cost = CounterMetricFamily(
            "dap_llm_cost_usd", "LLM cost at list price", labels=["arm", "basis"]
        )
        for arm, n, paid, shadow in self.data.llm:
            calls.add_metric([arm], n)
            cost.add_metric([arm, "paid"], paid)
            cost.add_metric([arm, "shadow"], shadow)
        yield calls
        yield cost
        router = CounterMetricFamily(
            "dap_router_decisions", "Router decisions", labels=["policy", "arm"]
        )
        for policy, arm, n in self.data.router:
            router.add_metric([policy, arm], n)
        yield router


def render(data: Snapshot) -> bytes:
    registry = CollectorRegistry()
    registry.register(SnapshotCollector(data))
    return generate_latest(registry)
