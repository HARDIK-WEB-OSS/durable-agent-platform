import random
from pathlib import Path

import numpy as np

from dap.router.bandits import LinUCB
from dap.router.classifier import ClassifierConfig
from dap.router.experiment import context_transformer
from dap.router.features import HAND_FEATURES, handcrafted
from dap.router.policy import (
    CascadePolicy,
    Featurizer,
    FixedPolicy,
    LinUCBPolicy,
    UniformPolicy,
    load_policy,
    save_artifact,
)

TASKS = ["How many apples are left?\n\nx", "Write a python function to sort a list.\n\ny"] * 10


def fitted(labels: list[int]) -> object:
    x = np.array([handcrafted("gsm8k", t) for t in TASKS])
    return ClassifierConfig(len(HAND_FEATURES), 0, 1.0).build().fit(x, labels)


async def test_cascade_without_embeddings_routes_by_probability() -> None:
    models = {"cheap": fitted([1, 0] * 10), "mid": fitted([1, 0] * 10)}
    policy = CascadePolicy(models, 0.5, 0.5, Featurizer(False, None))
    easy = await policy.decide(TASKS[0], {"family": "gsm8k"})
    hard = await policy.decide(TASKS[1], {"family": "gsm8k"})
    assert (easy.arm, hard.arm) == ("cheap", "strong")
    assert easy.propensity == 1.0 and easy.context["p_cheap"] > 0.5


async def test_uniform_policy_logs_its_propensity() -> None:
    decision = await UniformPolicy(rng=random.Random(0)).decide("t", {})
    assert decision.propensity == 1 / 3 and decision.arm in ("cheap", "mid", "strong")


async def test_fixed_policy_and_loading(tmp_path: Path) -> None:
    assert (await load_policy(tmp_path / "none", "mid", None).decide("t", {})).arm == "mid"
    assert (await FixedPolicy("strong").decide("t", {})).propensity == 1.0


async def test_linucb_policy_round_trips_through_the_artifact(tmp_path: Path) -> None:
    raw = np.random.default_rng(0).normal(size=(30, len(HAND_FEATURES) + 768))
    transformer = context_transformer(raw)
    bandit = LinUCB(3, 1 + len(HAND_FEATURES) + 8, alpha=0.1)

    class FakeEmbedder:
        async def embed(self, inputs: list[str]) -> list[list[float]]:
            return [[0.0] * 768 for _ in inputs]

    path = tmp_path / "router.joblib"
    save_artifact(path, {"linucb": {"transformer": transformer, "bandit": bandit}})
    policy = load_policy(path, "linucb", FakeEmbedder())  # type: ignore[arg-type]
    assert isinstance(policy, LinUCBPolicy)
    decision = await policy.decide("Count the singers.\n\nz", {"family": "spider"})
    assert decision.arm == "cheap"  # untrained: equal UCBs, ties go to the cheapest arm
    assert len(decision.context["ucb"]) == 3
