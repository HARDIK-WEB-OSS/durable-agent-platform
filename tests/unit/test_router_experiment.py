import numpy as np
import pytest

from dap.router import experiment
from dap.router.data import RouterData
from dap.router.experiment import Split, off_policy_study, run_stage
from dap.router.features import HAND_FEATURES
from dap.router.scoring import LAMBDAS, reward_spec


def synthetic_split(n: int, seed: int, name: str) -> Split:
    rng = np.random.default_rng(seed)
    families = rng.choice(["gsm8k", "mbpp", "spider"], size=n)
    hand = rng.normal(size=(n, len(HAND_FEATURES)))
    emb = rng.normal(size=(n, 20))
    easy = hand[:, 3] + 0.5 * rng.normal(size=n) > 0
    scores = np.column_stack(
        [easy & (rng.random(n) < 0.8), easy | (rng.random(n) < 0.3), rng.random(n) < 0.9]
    ).astype(float)
    costs = np.tile([1e-6, 2e-6, 1e-4], (n, 1))
    data = RouterData(
        task_ids=[f"{name}{i}" for i in range(n)],
        families=families,
        splits=np.array([name] * n),
        prompts=[""] * n,
        scores=scores,
        costs=costs,
    )
    return Split(data, np.hstack([hand, emb]))


@pytest.fixture(autouse=True)
def fewer_seeds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(experiment, "SEEDS", (0, 1))
    monkeypatch.setattr(
        experiment,
        "BANDIT_GRID",
        {"LinUCB": (0.1, 1.0), "epsilon-greedy": (0.1,), "Thompson": (0.1,)},
    )


def test_val_stage_freezes_choices_and_test_stage_reuses_them() -> None:
    train, val, test = (
        synthetic_split(120, 0, "train"),
        synthetic_split(40, 1, "val"),
        synthetic_split(40, 2, "test"),
    )
    val_result, frozen = run_stage(train, val, None)
    _, again = run_stage(train, val, None)
    assert frozen == again  # deterministic
    assert set(frozen["lambdas"]) == {str(lam) for lam in LAMBDAS}
    for lam in LAMBDAS:
        names = [r.name for r in val_result.tables[lam]]
        assert names[:6] == [
            "always-cheap",
            "always-mid",
            "always-strong",
            "random",
            "family rule",
            "classifier",
        ]
        assert len(names) == 9
    snapshot = repr(frozen)
    test_result, returned = run_stage(train, test, frozen)
    assert returned is frozen and repr(frozen) == snapshot
    assert test_result.sweep_cloud == []
    assert len(test_result.regret["LinUCB"]) == 160
    assert all(0 < d["propensity"] <= 1 for d in val_result.decisions)


def test_off_policy_study_is_close_to_truth() -> None:
    train, val = synthetic_split(120, 0, "train"), synthetic_split(60, 1, "val")
    result, _ = run_stage(train, val, None)
    for row in off_policy_study(train, val, reward_spec(train.data, 0.3), result.targets):
        assert row.ips_mean == pytest.approx(row.truth, abs=0.1)
        assert row.dr_mean == pytest.approx(row.truth, abs=0.1)
