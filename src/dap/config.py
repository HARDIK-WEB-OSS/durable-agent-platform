from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # hide_input_in_errors: a validation error must not print the raw settings (passwords, API
    # keys) into the host's logs.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,
        hide_input_in_errors=True,
    )

    postgres_user: str = "dap"
    postgres_password: SecretStr
    postgres_db: str = "dap"
    postgres_host: str = "localhost"
    postgres_port: int = 5434
    postgres_ssl: bool = False  # true for hosted Postgres that requires TLS (e.g. Neon)

    worker_lease_seconds: float = 10.0
    worker_poll_seconds: float = 0.5
    retry_base_seconds: float = 0.5
    retry_cap_seconds: float = 30.0

    ollama_api_base: str = "http://localhost:11434"
    # false on hosts without Ollama (the hosted demo): cheap and mid are then not offered
    local_arms_enabled: bool = True
    local_num_ctx: int = 4096
    cheap_model: str = "ollama_chat/qwen2.5:1.5b"
    cheap_api_key: SecretStr | None = None
    mid_model: str | None = "ollama_chat/qwen2.5:3b"
    mid_api_key: SecretStr | None = None
    # Hosted LiteLLM model string, e.g. "groq/<model>"; unset until a provider is chosen.
    strong_model: str | None = None
    strong_api_key: SecretStr | None = None
    llm_hosted_rpm: float = Field(default=30.0, gt=0)
    # Sent only to hosted models LiteLLM marks as reasoning models; hidden thinking tokens
    # count toward max_tokens, so a low effort keeps room for the actual answer.
    llm_reasoning_effort: Literal["low", "medium", "high"] | None = "low"
    # Hosted models get the agent's tools as native function calls instead of a JSON schema:
    # gpt-oss on Groq answers "call final_answer" with an empty reply in JSON mode.
    llm_hosted_native_tools: bool = True
    llm_timeout_seconds: float = 180.0
    llm_max_retries: int = 2
    llm_price_overrides: dict[str, tuple[float, float]] = {}
    llm_shadow_anchor: str = "deepinfra/Qwen/Qwen2.5-7B-Instruct"

    agent_max_steps: int = Field(default=12, gt=0)  # LLM turns per run
    agent_timeout_seconds: float = Field(default=900.0, gt=0)  # wall clock per run
    agent_max_tokens: int = Field(default=512, gt=0)  # per LLM turn
    agent_max_observation_chars: int = Field(default=2000, gt=0)

    # Embedding dimension is fixed by migration 0004 (vector(768)).
    embedding_model: str = "nomic-embed-text"
    # Router for runs submitted with arm "auto": cheap | mid | strong | uniform | classifier |
    # linucb. classifier and linucb load router_path, written by scripts/run_benchmark.py.
    router_policy: Literal["cheap", "mid", "strong", "uniform", "classifier", "linucb"] | None = (
        None
    )
    router_path: Path = Path("data/router/router_v1.joblib")
    # "production" turns on the startup checks in check_production (missing settings stop the
    # app and the worker from starting) and HSTS. Anything else is a developer setup.
    app_env: Literal["dev", "production"] = "dev"
    # Operator token: sees and cancels every run. When neither token setting is set, the API is
    # open (local development only; refused in production).
    api_token: SecretStr | None = None
    # Per-tester tokens as JSON {"<tester id>": "<token>"}. Use pseudonymous ids (t01, t02...),
    # never names or emails: the id is stored with each run. A tester only sees their own runs.
    api_tokens: dict[str, SecretStr] = {}
    # New runs allowed per UTC day (idempotent replays do not count). None = unlimited.
    runs_per_tester_per_day: int | None = Field(default=None, ge=1)
    runs_per_day_total: int | None = Field(default=None, ge=1)
    # Run one worker inside the API process (single-service, low-memory hosts)
    embedded_worker: bool = False
    search_top_k: int = Field(default=4, gt=0)

    sql_data_dir: Path = Path("data/sql")
    sql_timeout_seconds: float = Field(default=5.0, gt=0)

    # Set false on hosts that cannot run Docker; the tool is then not offered to the model.
    python_exec_enabled: bool = True
    sandbox_image: str = (
        "python:3.11-slim@sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535"
    )
    sandbox_timeout_seconds: float = Field(default=10.0, gt=0)

    @model_validator(mode="after")
    def check_production(self) -> "Settings":
        if self.app_env != "production":
            return self
        problems = []
        if not self.api_tokens:
            problems.append("API_TOKENS (per-tester tokens) is empty")
        weak = [
            name
            for name, tok in [("API_TOKEN", self.api_token), *self.api_tokens.items()]
            if tok is not None and len(tok.get_secret_value()) < 24
        ]
        if weak:
            problems.append(f"tokens shorter than 24 characters: {weak}")
        if self.postgres_password.get_secret_value() in ("", "change-me", "dap"):
            problems.append("POSTGRES_PASSWORD is a placeholder")
        if self.runs_per_tester_per_day is None or self.runs_per_day_total is None:
            problems.append("RUNS_PER_TESTER_PER_DAY and RUNS_PER_DAY_TOTAL must be set")
        if self.strong_model and self.strong_api_key is None:
            problems.append("STRONG_MODEL is set without STRONG_API_KEY")
        if not self.local_arms_enabled and not self.strong_model:
            problems.append("no arm configured: set STRONG_MODEL or LOCAL_ARMS_ENABLED=true")
        if problems:
            raise ValueError("refusing to start with APP_ENV=production: " + "; ".join(problems))
        return self

    @property
    def database_url(self) -> str:
        password = self.postgres_password.get_secret_value()
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
            + ("?ssl=require" if self.postgres_ssl else "")
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
