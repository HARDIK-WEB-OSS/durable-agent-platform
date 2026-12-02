import pytest
from pydantic import SecretStr, ValidationError

from dap.config import Settings

GOOD = {
    "app_env": "production",
    "postgres_password": "a-real-database-password",
    "api_tokens": {"t01": "x" * 32},
    "runs_per_tester_per_day": 5,
    "runs_per_day_total": 40,
    "local_arms_enabled": False,
    "strong_model": "groq/openai/gpt-oss-120b",
    "strong_api_key": "gsk-test",
}


def make(**changes: object) -> Settings:
    return Settings(_env_file=None, **{**GOOD, **changes})  # type: ignore[arg-type]


def test_complete_production_settings_start() -> None:
    s = make()
    assert s.api_tokens["t01"] == SecretStr("x" * 32)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"api_tokens": {}}, "API_TOKENS"),
        ({"api_tokens": {"t01": "short"}}, "shorter than 24"),
        ({"api_token": "short"}, "shorter than 24"),
        ({"postgres_password": "change-me"}, "POSTGRES_PASSWORD"),
        ({"runs_per_day_total": None}, "RUNS_PER_DAY_TOTAL"),
        ({"strong_api_key": None}, "STRONG_API_KEY"),
        ({"strong_model": None}, "no arm configured"),
    ],
)
def test_production_refuses_to_start_without_required_settings(
    change: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        make(**change)


def test_dev_mode_needs_none_of_it() -> None:
    s = Settings(_env_file=None, postgres_password="x")
    assert s.app_env == "dev" and not s.api_tokens and s.runs_per_day_total is None


def test_startup_errors_never_print_secrets() -> None:
    with pytest.raises(ValidationError) as err:
        make(api_tokens={}, strong_api_key="gsk-very-secret-value")
    assert "gsk-very-secret-value" not in str(err.value)
    assert "a-real-database-password" not in str(err.value)
