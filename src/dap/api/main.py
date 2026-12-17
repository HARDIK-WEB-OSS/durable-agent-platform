"""HTTP API: submit, inspect and cancel agent runs; health and Prometheus metrics.

    uv run uvicorn dap.api.main:create_app --factory --port 8000

The API writes runs and reads state; workers (python -m dap.engine.worker) execute them.
With EMBEDDED_WORKER=true the API process also runs one worker as a background task: one
Python process instead of two, for single-service hosts with little memory (the demo).
Logs carry run ids and status codes, never task text or model output.
"""

import asyncio
import socket
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response

from dap.agent.loop import build_runtime
from dap.api.auth import TokenTable
from dap.api.pages import pages
from dap.api.routes_runs import ops, router
from dap.config import Settings, get_settings
from dap.db.session import make_engine, make_sessionmaker
from dap.engine.runner import EngineConfig
from dap.engine.worker import Worker, default_handlers
from dap.llm.client import configured_arms
from dap.router.policy import AUTO_ARM

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin",
}
HSTS = "max-age=31536000"


Next = Callable[[Request], Awaitable[Response]]


def security_headers(production: bool) -> Callable[[Request, Next], Awaitable[Response]]:
    async def add(request: Request, call_next: Next) -> Response:
        response = await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        if request.url.path.startswith("/runs") or request.url.path == "/feedback":
            response.headers["Cache-Control"] = "no-store"
        if production:  # served only over HTTPS behind the host's TLS proxy
            response.headers["Strict-Transport-Security"] = HSTS
        return response

    return add


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = make_engine(settings)
        sm = make_sessionmaker(engine)
        app.state.sessionmaker = sm
        worker, task = None, None
        if settings.embedded_worker:
            runtime = await build_runtime(settings, sm)
            worker = Worker(
                f"api-{socket.gethostname()}",
                sm,
                {**default_handlers(), **runtime.handlers()},
                EngineConfig.from_settings(settings),
            )
            task = asyncio.create_task(worker.run())
        yield
        if worker is not None and task is not None:
            worker.stop.set()  # finishes the step in hand, then exits
            await task
        await engine.dispose()

    app = FastAPI(
        title="Durable Agent Platform",
        description="Beta for invited testers. Answers come from an AI model and can be wrong; "
        "they are not professional advice. See /privacy and /terms.",
        lifespan=lifespan,
    )
    app.middleware("http")(security_headers(settings.app_env == "production"))
    app.state.settings = settings
    app.state.tokens = TokenTable.from_settings(settings)
    arm_models: dict[str, str | None] = {
        name: arm.model for name, arm in configured_arms(settings).items()
    }
    if settings.router_policy:
        arm_models[AUTO_ARM] = None  # the router picks the model
    app.state.arm_models = arm_models
    app.state.arms = set(arm_models)
    app.state.disabled_tools = set() if settings.python_exec_enabled else {"python_exec"}
    app.include_router(router)
    app.include_router(ops)
    app.include_router(pages)
    return app
