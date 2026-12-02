"""Contextual bandits from scratch in NumPy: epsilon-greedy, LinUCB, linear Thompson sampling.

Each arm a keeps its own ridge regression of reward on context x (disjoint linear model):
    A_a = ridge * I + sum x x^T,   b_a = sum r x,   theta_a = solve(A_a, b_a)
Every policy returns the probability with which it chose its arm (its propensity), so its
decisions can be logged and used later for off-policy evaluation.
"""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float64]


class Policy(Protocol):
    name: str

    def choose(self, x: Vector, rng: np.random.Generator) -> tuple[int, float]: ...

    def update(self, x: Vector, arm: int, reward: float) -> None: ...


@dataclass
class LinearArms:
    n_arms: int
    dim: int
    ridge: float = 1.0
    a: NDArray[np.float64] = field(init=False)
    b: NDArray[np.float64] = field(init=False)

    def __post_init__(self) -> None:
        self.a = np.stack([self.ridge * np.eye(self.dim) for _ in range(self.n_arms)])
        self.b = np.zeros((self.n_arms, self.dim))

    def theta(self, arm: int) -> Vector:
        return np.linalg.solve(self.a[arm], self.b[arm])

    def means(self, x: Vector) -> Vector:
        return np.array([self.theta(k) @ x for k in range(self.n_arms)])

    def update(self, x: Vector, arm: int, reward: float) -> None:
        self.a[arm] += np.outer(x, x)
        self.b[arm] += reward * x


def argmax(values: Vector) -> int:
    """Lowest index among the maxima, so ties break deterministically toward cheaper arms."""
    return int(np.flatnonzero(values == values.max())[0])


@dataclass
class EpsilonGreedy:
    n_arms: int
    dim: int
    epsilon: float = 0.1
    ridge: float = 1.0
    name: str = "epsilon-greedy"
    model: LinearArms = field(init=False)

    def __post_init__(self) -> None:
        self.model = LinearArms(self.n_arms, self.dim, self.ridge)

    def choose(self, x: Vector, rng: np.random.Generator) -> tuple[int, float]:
        greedy = argmax(self.model.means(x))
        arm = int(rng.integers(self.n_arms)) if rng.random() < self.epsilon else greedy
        explore = self.epsilon / self.n_arms
        return arm, explore + (1 - self.epsilon) * (arm == greedy)

    def update(self, x: Vector, arm: int, reward: float) -> None:
        self.model.update(x, arm, reward)


@dataclass
class LinUCB:
    n_arms: int
    dim: int
    alpha: float = 1.0
    ridge: float = 1.0
    name: str = "LinUCB"
    model: LinearArms = field(init=False)

    def __post_init__(self) -> None:
        self.model = LinearArms(self.n_arms, self.dim, self.ridge)

    def ucb(self, x: Vector) -> Vector:
        bonus = [np.sqrt(x @ np.linalg.solve(self.model.a[k], x)) for k in range(self.n_arms)]
        return self.model.means(x) + self.alpha * np.array(bonus)

    def choose(self, x: Vector, rng: np.random.Generator) -> tuple[int, float]:
        return argmax(self.ucb(x)), 1.0  # deterministic given its history

    def update(self, x: Vector, arm: int, reward: float) -> None:
        self.model.update(x, arm, reward)


@dataclass
class LinThompson:
    """theta_k ~ N(theta_hat_k, v^2 A_k^-1), drawn as theta_hat + v * solve(L^T, z), A = L L^T."""

    n_arms: int
    dim: int
    v: float = 0.3
    ridge: float = 1.0
    propensity_draws: int = 200
    name: str = "Thompson"
    model: LinearArms = field(init=False)

    def __post_init__(self) -> None:
        self.model = LinearArms(self.n_arms, self.dim, self.ridge)

    def sample_scores(self, x: Vector, rng: np.random.Generator, draws: int) -> NDArray[np.float64]:
        scores = np.empty((draws, self.n_arms))
        for k in range(self.n_arms):
            chol = np.linalg.cholesky(self.model.a[k])
            z = rng.standard_normal((self.dim, draws))
            thetas = self.model.theta(k)[:, None] + self.v * np.linalg.solve(chol.T, z)
            scores[:, k] = x @ thetas
        return scores

    def choose(self, x: Vector, rng: np.random.Generator) -> tuple[int, float]:
        arm = argmax(self.sample_scores(x, rng, 1)[0])
        # The propensity has no closed form; estimate it by Monte Carlo with a separate stream.
        mc = self.sample_scores(
            x, np.random.default_rng(rng.integers(2**32)), self.propensity_draws
        )
        share = float(np.mean(mc.argmax(axis=1) == arm))
        return arm, max(share, 1.0 / self.propensity_draws)

    def update(self, x: Vector, arm: int, reward: float) -> None:
        self.model.update(x, arm, reward)
