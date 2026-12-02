from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dap.evals.loaders import Task
from dap.evals.split import SplitTask
from dap.llm.embeddings import EMBEDDING_DIM
from dap.router.classifier import (
    CHEAP,
    MID,
    STRONG,
    ClassifierConfig,
    best_point,
    cascade,
    cross_validate,
    pareto,
    sweep,
)
from dap.router.data import ResultRow, RouterData, build_data
from dap.router.features import (
    HAND_FEATURES,
    embed_prompts,
    feature_matrix,
    hand_matrix,
    handcrafted,
    question,
)
from dap.router.scoring import RewardSpec, reward_spec, score_choices


def split_task(task_id: str, family: str = "gsm8k", split: str = "train") -> SplitTask:
    task = Task(id=task_id, dataset=family, prompt=f"q {task_id}\n\nrules", tools=(), reference={})  # type: ignore[arg-type]
    return SplitTask(task, split)  # type: ignore[arg-type]


def tiny_data() -> RouterData:
    return RouterData(
        task_ids=["a", "b", "c", "d"],
        families=np.array(["gsm8k"] * 4),
        splits=np.array(["train"] * 4),
        prompts=["a", "b", "c", "d"],
        scores=np.array([[1, 1, 1], [0, 1, 1], [0, 0, 1], [0, 0, 0]], dtype=float),
        costs=np.array([[1, 2, 10]] * 4, dtype=float),
    )


def test_question_drops_the_fixed_instructions() -> None:
    assert question("How many apples?\n\nGive a number only.") == "How many apples?"


def test_handcrafted_features() -> None:
    row = dict(
        zip(
            HAND_FEATURES,
            handcrafted("spider", "Count the 3 singers by average age.\n\nx"),
            strict=True,
        )
    )
    assert (row["family_gsm8k"], row["family_spider"]) == (0.0, 1.0)
    assert row["numbers"] == 1.0
    assert row["sql_words"] == 2.0  # count, average


def test_build_data_drops_tasks_with_an_errored_or_missing_arm() -> None:
    tasks = [split_task("t1"), split_task("t2"), split_task("t3")]
    rows = [
        ResultRow(t, a, "correct", 0.1, 1.0)
        for t in ("t1", "t2")
        for a in ("cheap", "mid", "strong")
    ]
    rows[3] = ResultRow("t2", "cheap", "error", 0.0, None)
    data, dropped = build_data(tasks, rows)
    assert data.task_ids == ["t1"]
    assert dropped == ["t2", "t3"]
    assert data.scores.tolist() == [[1.0, 1.0, 1.0]]


def test_score_choices_by_hand() -> None:
    spec = RewardSpec(lam=1.0, cost_ref=10.0)
    result = score_choices("p", tiny_data(), np.array([CHEAP, MID, STRONG, CHEAP]), spec)
    assert result.accuracy == 0.75
    assert result.cost_per_task == pytest.approx((1 + 2 + 10 + 1) / 4)
    assert result.cost_per_correct == pytest.approx(14 / 3)
    assert result.reward == pytest.approx((0.9 + 0.8 + 0.0 - 0.1) / 4)
    assert result.arm_share == (0.5, 0.25, 0.25)


def test_reward_spec_uses_mean_strong_cost() -> None:
    assert reward_spec(tiny_data(), 0.3) == RewardSpec(0.3, 10.0)


def test_cascade_order() -> None:
    p_cheap = np.array([0.9, 0.2, 0.2])
    p_mid = np.array([0.0, 0.8, 0.1])
    assert cascade(p_cheap, p_mid, 0.5, 0.5).tolist() == [CHEAP, MID, STRONG]


def test_sweep_finds_the_oracle_cascade_when_probabilities_are_perfect() -> None:
    data = tiny_data()
    p_cheap, p_mid = data.scores[:, 0], data.scores[:, 1]
    best = best_point(sweep(p_cheap, p_mid, data, RewardSpec(0.3, 10.0)))
    assert best.result.accuracy == 0.75
    assert best.result.arm_share == (0.25, 0.25, 0.5)


def test_pareto_keeps_only_undominated_points() -> None:
    points = [(1.0, 0.5), (2.0, 0.4), (2.0, 0.7), (3.0, 0.7), (4.0, 0.9)]
    assert pareto(points) == [(1.0, 0.5), (2.0, 0.7), (4.0, 0.9)]


def synthetic(n: int = 120, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    hand = rng.normal(size=(n, len(HAND_FEATURES)))
    emb = rng.normal(size=(n, 20))
    y = (hand[:, 3] + emb[:, 0] > 0).astype(np.int64)
    return feature_matrix(hand, emb), y


def test_cross_validation_learns_a_real_signal() -> None:
    x, y = synthetic()
    result = cross_validate(ClassifierConfig(len(HAND_FEATURES), 4, 1.0), x, y)
    assert len(result.fold_auc) == 5
    assert result.auc > 0.8
    assert 0 <= result.brier < 0.25


def test_cross_validation_on_noise_is_near_chance() -> None:
    x, _ = synthetic()
    y = np.random.default_rng(1).integers(0, 2, len(x))
    assert cross_validate(ClassifierConfig(len(HAND_FEATURES), 4, 1.0), x, y).auc < 0.7


def test_scaler_and_pca_are_fit_only_on_the_rows_given() -> None:
    x, y = synthetic()
    model = ClassifierConfig(len(HAND_FEATURES), 4, 1.0).build().fit(x[:50], y[:50])
    features = model.named_steps["features"]
    assert features.named_transformers_["hand"].n_samples_seen_ == 50
    assert features.named_transformers_["emb"].named_steps["pca"].n_samples_ == 50


def test_hand_matrix_shape() -> None:
    assert hand_matrix(["gsm8k", "mbpp"], ["a", "b"]).shape == (2, len(HAND_FEATURES))


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def embed(self, inputs: list[str]) -> list[list[float]]:
        self.calls.append(inputs)
        return [[float(len(t))] * EMBEDDING_DIM for t in inputs]


async def test_embeddings_are_cached_by_question_text(tmp_path: Path) -> None:
    fake: Any = FakeEmbedder()
    cache = tmp_path / "emb.npz"
    first = await embed_prompts(["ab\n\nx", "abc\n\ny", "ab\n\nz"], cache, fake)
    assert len(fake.calls) == 1
    assert sorted(fake.calls[0]) == ["classification: ab", "classification: abc"]
    again = await embed_prompts(["abc\n\nq"], cache, fake)
    assert len(fake.calls) == 1
    assert np.array_equal(again[0], first[1])
