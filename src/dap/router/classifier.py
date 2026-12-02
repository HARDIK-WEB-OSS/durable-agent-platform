"""Classifier router: logistic regression predicts whether a cheaper arm will pass a task.

Two models: P(cheap passes) and P(mid passes). The cascade sends a task to cheap if
P(cheap) >= t_cheap, else to mid if P(mid) >= t_mid, else to strong. The models are fit on the
training split (scaling and PCA inside the pipeline); the thresholds are tuned on validation only.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from dap.router.data import ARMS, RouterData
from dap.router.features import feature_transformer
from dap.router.scoring import PolicyResult, RewardSpec, score_choices

CHEAP, MID, STRONG = (ARMS.index(a) for a in ("cheap", "mid", "strong"))
THRESHOLDS: NDArray[np.float64] = np.round(np.append(np.linspace(0.0, 1.0, 21), 1.01), 2)


@dataclass(frozen=True)
class ClassifierConfig:
    n_hand: int
    n_pca: int  # 0 = handcrafted features only
    c: float

    @property
    def name(self) -> str:
        return f"hand+pca{self.n_pca} C={self.c:g}" if self.n_pca else f"hand C={self.c:g}"

    def build(self) -> Pipeline:
        return Pipeline(
            [
                ("features", feature_transformer(self.n_hand, self.n_pca)),
                ("lr", LogisticRegression(C=self.c, max_iter=2000)),
            ]
        )


@dataclass(frozen=True)
class CVResult:
    config: ClassifierConfig
    fold_auc: tuple[float, ...]
    oof_prob: NDArray[np.float64]
    brier: float
    calibration: tuple[NDArray[np.float64], NDArray[np.float64]]  # (fraction positive, mean prob)

    @property
    def auc(self) -> float:
        return float(np.mean(self.fold_auc))

    @property
    def auc_std(self) -> float:
        return float(np.std(self.fold_auc))


def cross_validate(
    config: ClassifierConfig,
    x: NDArray[np.float64],
    y: NDArray[np.int64],
    folds: int = 5,
    seed: int = 2026,
) -> CVResult:
    """Stratified k-fold; every transform is refit inside each training fold."""
    oof = np.zeros(len(y))
    aucs: list[float] = []
    for train_idx, test_idx in StratifiedKFold(folds, shuffle=True, random_state=seed).split(x, y):
        model = config.build().fit(x[train_idx], y[train_idx])
        oof[test_idx] = model.predict_proba(x[test_idx])[:, 1]
        aucs.append(float(roc_auc_score(y[test_idx], oof[test_idx])))
    frac, mean = calibration_curve(y, oof, n_bins=5, strategy="quantile")
    return CVResult(config, tuple(aucs), oof, float(brier_score_loss(y, oof)), (frac, mean))


def select_config(results: Sequence[CVResult]) -> CVResult:
    """Highest mean CV AUC; ties go to the simpler model (fewer PCA components, stronger C)."""
    return max(results, key=lambda r: (round(r.auc, 3), -r.config.n_pca, -r.config.c))


def cascade(
    p_cheap: NDArray[np.float64], p_mid: NDArray[np.float64], t_cheap: float, t_mid: float
) -> NDArray[np.int64]:
    return np.where(p_cheap >= t_cheap, CHEAP, np.where(p_mid >= t_mid, MID, STRONG)).astype(
        np.int64
    )


@dataclass(frozen=True)
class SweepPoint:
    t_cheap: float
    t_mid: float
    result: PolicyResult


def sweep(
    p_cheap: NDArray[np.float64],
    p_mid: NDArray[np.float64],
    data: RouterData,
    spec: RewardSpec,
    grid: NDArray[np.float64] = THRESHOLDS,
) -> list[SweepPoint]:
    return [
        SweepPoint(
            float(tc),
            float(tm),
            score_choices("cascade", data, cascade(p_cheap, p_mid, tc, tm), spec),
        )
        for tc in grid
        for tm in grid
    ]


def best_point(points: Sequence[SweepPoint]) -> SweepPoint:
    """Highest mean reward; ties go to the lower cost, then to the higher thresholds."""
    return max(
        points,
        key=lambda p: (round(p.result.reward, 6), -p.result.cost_per_task, p.t_cheap, p.t_mid),
    )


def pareto(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """(cost, accuracy) points not beaten on both: cheaper-or-equal and at least as accurate."""
    front: list[tuple[float, float]] = []
    for cost, acc in sorted(set(points), key=lambda p: (p[0], -p[1])):
        if not front or acc > front[-1][1]:
            front.append((cost, acc))
    return front
