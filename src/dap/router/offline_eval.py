"""Offline evaluation of routing policies.

Replay: every arm ran every task, so the reward of whatever arm a policy picks is known exactly.
The policy only sees the reward of its own pick, as it would in production.

IPS and doubly robust (DR): estimate a target policy's value from logs of a *different*,
randomized logging policy that saw only one arm per task:
    IPS = mean( pi(a_i|x_i) / p_i * r_i )
    DR  = mean( sum_a pi(a|x_i) q(x_i, a) + pi(a_i|x_i) / p_i * (r_i - q(x_i, a_i)) )
where p_i is the logged propensity and q is a reward model fit on separate logged data.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from dap.router.bandits import LinearArms, Policy

Matrix = NDArray[np.float64]


@dataclass(frozen=True)
class ReplayLog:
    arms: NDArray[np.int64]
    propensities: Matrix
    rewards: Matrix
    regret: Matrix  # per step: best reward on that task minus the reward obtained


def replay(policy: Policy, x: Matrix, rewards: Matrix, rng: np.random.Generator) -> ReplayLog:
    n = len(x)
    arms = np.empty(n, dtype=np.int64)
    props, got = np.empty(n), np.empty(n)
    for t in range(n):
        arm, p = policy.choose(x[t], rng)
        policy.update(x[t], arm, float(rewards[t, arm]))
        arms[t], props[t], got[t] = arm, p, rewards[t, arm]
    return ReplayLog(arms, props, got, rewards.max(axis=1) - got)


def one_hot(choices: NDArray[np.int64], n_arms: int) -> Matrix:
    out = np.zeros((len(choices), n_arms))
    out[np.arange(len(choices)), choices] = 1.0
    return out


@dataclass(frozen=True)
class Logged:
    arms: NDArray[np.int64]
    propensities: Matrix
    rewards: Matrix


def log_uniform(rewards: Matrix, rng: np.random.Generator) -> Logged:
    n, k = rewards.shape
    arms: NDArray[np.int64] = np.asarray(rng.integers(k, size=n), dtype=np.int64)
    return Logged(arms, np.full(n, 1.0 / k), rewards[np.arange(n), arms])


def ips(target: Matrix, logged: Logged) -> float:
    idx = np.arange(len(logged.arms))
    weights = target[idx, logged.arms] / logged.propensities
    return float(np.mean(weights * logged.rewards))


def doubly_robust(target: Matrix, logged: Logged, q: Matrix) -> float:
    idx = np.arange(len(logged.arms))
    direct = (target * q).sum(axis=1)
    weights = target[idx, logged.arms] / logged.propensities
    correction = weights * (logged.rewards - q[idx, logged.arms])
    return float(np.mean(direct + correction))


def reward_model(x: Matrix, logged: Logged, n_arms: int, ridge: float = 1.0) -> LinearArms:
    model = LinearArms(n_arms, x.shape[1], ridge)
    for xi, arm, r in zip(x, logged.arms, logged.rewards, strict=True):
        model.update(xi, int(arm), float(r))
    return model


def predict_rewards(model: LinearArms, x: Matrix) -> Matrix:
    thetas = np.stack([model.theta(k) for k in range(model.n_arms)])
    return x @ thetas.T


def true_value(target: Matrix, rewards: Matrix) -> float:
    return float(np.mean((target * rewards).sum(axis=1)))
