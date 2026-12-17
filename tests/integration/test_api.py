import asyncio
import uuid
from collections.abc import AsyncIterator

import httpx
import pytest
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from dap.api.main import create_app
from dap.config import Settings
from dap.db import repo
from dap.db.models import RouterDecision, Step
from dap.llm.client import LLMResult
from dap.llm.client import record_llm_call as record
from dap.states import RunStatus, StepStatus

pytestmark = pytest.mark.integration

SM = async_sessionmaker[AsyncSession]


def client_for(settings: Settings, sm: SM) -> httpx.AsyncClient:
    app = create_app(settings)
    app.state.sessionmaker = sm
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.fixture
async def api(settings: Settings, sessionmaker: SM) -> AsyncIterator[httpx.AsyncClient]:
    async with client_for(settings, sessionmaker) as c:
        yield c


async def test_create_get_and_list_events(api: httpx.AsyncClient) -> None:
    r = await api.post(
        "/runs", json={"task": "What is 2+2?", "arm": "mid", "tools": ["calculator"]}
    )
    assert r.status_code == 201
    run = r.json()
    assert (run["status"], run["arm"], run["llm_calls"]) == ("pending", "mid", 0)
    got = await api.get(f"/runs/{run['id']}")
    assert got.json()["id"] == run["id"]
    events = (await api.get(f"/runs/{run['id']}/events")).json()
    assert [e["type"] for e in events] == ["run.created", "step.created"]


async def test_unknown_run_is_404(api: httpx.AsyncClient) -> None:
    assert (await api.get(f"/runs/{uuid.uuid4()}")).status_code == 404
    assert (await api.get(f"/runs/{uuid.uuid4()}/events")).status_code == 404


async def test_bad_input_is_422(api: httpx.AsyncClient) -> None:
    assert (await api.post("/runs", json={"task": "", "arm": "mid"})).status_code == 422
    assert (await api.post("/runs", json={"task": "x", "arm": "huge"})).status_code == 422
    r = await api.post("/runs", json={"task": "x", "arm": "mid", "tools": ["rm_rf"]})
    assert r.status_code == 422
    assert (await api.post("/runs", json={"task": "x", "arm": "auto"})).status_code == 422


async def test_idempotency_key_returns_the_same_run_even_when_raced(api: httpx.AsyncClient) -> None:
    body = {"task": "same", "arm": "mid"}
    headers = {"Idempotency-Key": "abc-123"}
    replies = await asyncio.gather(
        *(api.post("/runs", json=body, headers=headers) for _ in range(5))
    )
    ids = {r.json()["id"] for r in replies}
    assert len(ids) == 1
    assert sorted(r.status_code for r in replies) == [200, 200, 200, 200, 201]


async def test_cancel_pending_run_cancels_its_steps(
    api: httpx.AsyncClient, sessionmaker: SM
) -> None:
    run_id = (await api.post("/runs", json={"task": "x", "arm": "mid"})).json()["id"]
    r = await api.post(f"/runs/{run_id}/cancel")
    assert r.status_code == 200 and r.json()["status"] == "cancelled"
    async with sessionmaker() as s:
        statuses = (
            await s.scalars(select(Step.status).where(Step.run_id == uuid.UUID(run_id)))
        ).all()
    assert statuses == [StepStatus.CANCELLED]
    assert (await api.post(f"/runs/{run_id}/cancel")).status_code == 409


async def test_token_protects_runs_but_not_health(settings: Settings, sessionmaker: SM) -> None:
    secured = settings.model_copy(update={"api_token": SecretStr("s3cret")})
    async with client_for(secured, sessionmaker) as c:
        assert (await c.post("/runs", json={"task": "x", "arm": "mid"})).status_code == 401
        bad = {"Authorization": "Bearer nope"}
        assert (await c.get(f"/runs/{uuid.uuid4()}", headers=bad)).status_code == 401
        ok = {"Authorization": "Bearer s3cret"}
        assert (
            await c.post("/runs", json={"task": "x", "arm": "mid"}, headers=ok)
        ).status_code == 201
        assert (await c.get("/health")).json() == {"status": "ok", "database": "ok"}


async def test_metrics_count_runs_cost_retries_and_router_choices(
    api: httpx.AsyncClient, sessionmaker: SM
) -> None:
    run_id = uuid.UUID((await api.post("/runs", json={"task": "x", "arm": "mid"})).json()["id"])
    result = LLMResult(
        arm="mid",
        model="m",
        content="",
        tokens_in=1,
        tokens_out=1,
        cost_usd=0.5,
        shadow_cost_usd=0.75,
        price_basis="modeled",
        latency_s=0.1,
        wall_s=0.1,
        calls=2,
    )
    async with sessionmaker.begin() as s:
        await record(s, run_id, result)
        s.add(
            RouterDecision(run_id=run_id, policy="uniform", arm="mid", propensity=1 / 3, context={})
        )
        step = (await s.scalars(select(Step).where(Step.run_id == run_id))).one()
        step.attempts = 3
    text = (await api.get("/metrics")).text
    assert 'dap_runs{status="pending"} 1.0' in text
    assert "dap_step_retries_total 2.0" in text
    assert 'dap_llm_calls_total{arm="mid"} 2.0' in text
    assert 'dap_llm_cost_usd_total{arm="mid",basis="shadow"} 0.75' in text
    assert 'dap_router_decisions_total{arm="mid",policy="uniform"} 1.0' in text


async def test_run_view_sums_llm_cost(api: httpx.AsyncClient, sessionmaker: SM) -> None:
    run_id = uuid.UUID((await api.post("/runs", json={"task": "x", "arm": "mid"})).json()["id"])
    async with sessionmaker.begin() as s:
        await repo.try_transition_run(s, run_id, RunStatus.RUNNING)
    view = (await api.get(f"/runs/{run_id}")).json()
    assert view["status"] == "running" and view["cost_usd"] == 0.0


async def test_embedded_worker_runs_inside_the_api_process(
    settings: Settings, sessionmaker: SM
) -> None:
    from dap.engine import demo
    from dap.engine.runner import submit_run

    async with sessionmaker.begin() as s:
        run = await submit_run(s, "demo", demo.chain_spec(2))
    app = create_app(
        settings.model_copy(update={"embedded_worker": True, "python_exec_enabled": False})
    )
    async with app.router.lifespan_context(app):
        for _ in range(200):
            async with sessionmaker() as s:
                done = await repo.get_run(s, run.id)
            if done is not None and done.status == RunStatus.SUCCEEDED:
                break
            await asyncio.sleep(0.1)
    assert done is not None and done.status == RunStatus.SUCCEEDED


TESTERS = {
    "t01": SecretStr("token-of-tester-one-xxxxxx"),
    "t02": SecretStr("token-of-tester-two-xx"),
}
T1 = {"Authorization": "Bearer token-of-tester-one-xxxxxx"}
T2 = {"Authorization": "Bearer token-of-tester-two-xx"}
OP = {"Authorization": "Bearer operator-token"}


def beta(settings: Settings, **extra: object) -> Settings:
    return settings.model_copy(
        update={"api_token": SecretStr("operator-token"), "api_tokens": TESTERS, **extra}
    )


async def test_testers_see_only_their_own_runs_and_operator_sees_all(
    settings: Settings, sessionmaker: SM
) -> None:
    async with client_for(beta(settings), sessionmaker) as c:
        mine = (await c.post("/runs", json={"task": "x", "arm": "mid"}, headers=T1)).json()
        assert (await c.get(f"/runs/{mine['id']}", headers=T1)).status_code == 200
        for path in (f"/runs/{mine['id']}", f"/runs/{mine['id']}/events"):
            assert (await c.get(path, headers=T2)).status_code == 404
        assert (await c.post(f"/runs/{mine['id']}/cancel", headers=T2)).status_code == 404
        assert (await c.get(f"/runs/{mine['id']}", headers=OP)).status_code == 200
        bad = await c.post("/feedback", json={"message": "hi", "run_id": mine["id"]}, headers=T2)
        assert bad.status_code == 404
    async with sessionmaker() as s:
        run = await repo.get_run(s, uuid.UUID(mine["id"]))
    assert run is not None and run.input["owner"] == "t01"


async def test_idempotency_keys_are_per_tester(settings: Settings, sessionmaker: SM) -> None:
    key = {"Idempotency-Key": "same-key"}
    body = {"task": "x", "arm": "mid"}
    async with client_for(beta(settings), sessionmaker) as c:
        a = await c.post("/runs", json=body, headers=T1 | key)
        b = await c.post("/runs", json=body, headers=T2 | key)
        again = await c.post("/runs", json=body, headers=T1 | key)
    assert (a.status_code, b.status_code, again.status_code) == (201, 201, 200)
    assert a.json()["id"] != b.json()["id"] and again.json()["id"] == a.json()["id"]


async def test_daily_caps_per_tester_and_total(settings: Settings, sessionmaker: SM) -> None:
    capped = beta(settings, runs_per_tester_per_day=2, runs_per_day_total=3)
    body = {"task": "x", "arm": "mid"}
    async with client_for(capped, sessionmaker) as c:
        codes = [(await c.post("/runs", json=body, headers=T1)).status_code for _ in range(3)]
        assert codes == [201, 201, 429]
        replay = await c.post(
            "/runs", json=body, headers=T1 | {"Idempotency-Key": "k"}
        )  # a new idempotency key is still a new run
        assert replay.status_code == 429
        assert (await c.post("/runs", json=body, headers=T2)).status_code == 201
        total = await c.post("/runs", json=body, headers=T2)
        assert total.status_code == 429 and "beta's daily run limit" in total.json()["detail"]


async def test_max_turns_cannot_exceed_server_limit(settings: Settings, sessionmaker: SM) -> None:
    async with client_for(settings, sessionmaker) as c:
        over = settings.agent_max_steps + 1
        r = await c.post("/runs", json={"task": "x", "arm": "mid", "max_turns": over})
    assert r.status_code == 422


async def test_feedback_is_stored_with_tester_id(settings: Settings, sessionmaker: SM) -> None:
    from dap.db.models import Feedback

    async with client_for(beta(settings), sessionmaker) as c:
        assert (await c.post("/feedback", json={"message": "nice"})).status_code == 401
        r = await c.post("/feedback", json={"message": "nice"}, headers=T1)
        assert r.status_code == 201
        assert (await c.post("/feedback", json={"message": ""}, headers=T1)).status_code == 422
    async with sessionmaker() as s:
        rows = (await s.scalars(select(Feedback))).all()
    assert [(f.owner, f.message) for f in rows] == [("t01", "nice")]


async def test_options_need_a_token_and_list_the_arms(settings: Settings, sessionmaker: SM) -> None:
    capped = beta(settings, runs_per_tester_per_day=5)
    async with client_for(capped, sessionmaker) as c:
        assert (await c.get("/options")).status_code == 401
        mine = (await c.get("/options", headers=T1)).json()
        assert mine["runs_per_day"] == 5
        assert {"name": "mid", "model": settings.mid_model} in mine["arms"]
        assert (await c.get("/options", headers=OP)).json()["runs_per_day"] is None


async def test_public_pages_and_security_headers(settings: Settings, sessionmaker: SM) -> None:
    prod_like = beta(settings, app_env="dev")
    async with client_for(prod_like, sessionmaker) as c:
        for path in ("/", "/about", "/static/app.js", "/static/app.css", "/privacy", "/terms"):
            r = await c.get(path)
            assert r.status_code == 200, path
            assert r.headers["X-Content-Type-Options"] == "nosniff"
            assert r.headers["X-Frame-Options"] == "DENY"
        assert "Not advice." in (await c.get("/terms")).text
        assert "NOT financial, legal, medical" in (await c.get("/about")).text
        page = await c.get("/")
        assert page.headers["Content-Type"].startswith("text/html")
        assert "script-src 'self'" in page.headers["Content-Security-Policy"]
        assert "NOT financial, legal, medical" in page.text
        runs = await c.post("/runs", json={"task": "x", "arm": "mid"}, headers=T1)
        assert runs.headers["Cache-Control"] == "no-store"
        assert "Strict-Transport-Security" not in runs.headers
    hsts = prod_like.model_copy(update={"app_env": "production"})
    async with client_for(hsts, sessionmaker) as c:
        assert "max-age" in (await c.get("/health")).headers["Strict-Transport-Security"]
