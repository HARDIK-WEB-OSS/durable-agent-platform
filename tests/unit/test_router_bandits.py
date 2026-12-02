import numpy as np
import pytest

from dap.router.bandits import EpsilonGreedy, LinearArms, LinThompson, LinUCB
from dap.router.baselines import apply_rule, family_rule
from dap.router.data import RouterData
from dap.router.offline_eval import (
    Logged,
    doubly_robust,
    ips,
    log_uniform,
    one_hot,
    predict_rewards,
    replay,
    reward_model,
    true_value,
)
from dap.router.scoring import RewardSpec


def contextual_problem(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Arm 0 is best when x1 > 0, arm 2 otherwise; arm 1 is always mediocre."""
    rng = np.random.default_rng(seed)
    x = np.column_stack([np.ones(n), rng.normal(size=n)])
    rewards = np.column_stack([(x[:, 1] > 0) * 1.0, np.full(n, 0.4), (x[:, 1] <= 0) * 0.9])
    return x, rewards


def test_linear_arms_match_closed_form_ridge() -> None:
    model = LinearArms(n_arms=1, dim=2, ridge=1.0)
    xs = np.array([[1.0, 2.0], [1.0, -1.0], [1.0, 0.5]])
    ys = np.array([3.0, 0.0, 1.5])
    for x, y in zip(xs, ys, strict=True):
        model.update(x, 0, y)
    expected = np.linalg.solve(np.eye(2) + xs.T @ xs, xs.T @ ys)
    assert np.allclose(model.theta(0), expected)


def test_epsilon_greedy_propensities() -> None:
    policy = EpsilonGreedy(3, 1, epsilon=0.3)
    policy.update(np.ones(1), 2, 1.0)
    rng = np.random.default_rng(0)
    seen = {}
    for _ in range(300):
        arm, p = policy.choose(np.ones(1), rng)
        seen[arm] = p
    assert seen == {0: pytest.approx(0.1), 1: pytest.approx(0.1), 2: pytest.approx(0.8)}


def test_linucb_bonus_explores_an_untried_arm() -> None:
    policy = LinUCB(2, 1, alpha=1.0)
    for _ in range(20):
        policy.update(np.ones(1), 0, 0.5)
    arm, p = policy.choose(np.ones(1), np.random.default_rng(0))
    assert (arm, p) == (1, 1.0)


def test_linucb_without_exploration_is_greedy() -> None:
    policy = LinUCB(2, 1, alpha=0.0)
    policy.update(np.ones(1), 1, 1.0)
    assert policy.choose(np.ones(1), np.random.default_rng(0))[0] == 1


@pytest.mark.parametrize(
    "make",
    [
        lambda: EpsilonGreedy(3, 2, epsilon=0.1),
        lambda: LinUCB(3, 2, alpha=0.5),
        lambda: LinThompson(3, 2, v=0.3, propensity_draws=50),
    ],
)
def test_bandits_beat_random_on_a_contextual_problem(make: object) -> None:
    x, rewards = contextual_problem()
    log = replay(make(), x, rewards, np.random.default_rng(1))  # type: ignore[operator]
    random_regret = (rewards.max(axis=1) - rewards.mean(axis=1)).sum()
    assert log.regret.sum() < 0.35 * random_regret
    assert np.all((log.propensities > 0) & (log.propensities <= 1))


def test_ips_and_dr_on_a_hand_computed_example() -> None:
    logged = Logged(
        arms=np.array([0, 0]), propensities=np.array([0.5, 0.5]), rewards=np.array([1.0, 0.0])
    )
    target = one_hot(np.array([0, 0]), 2)
    assert ips(target, logged) == pytest.approx(1.0)  # (1/0.5*1 + 1/0.5*0) / 2
    q = np.full((2, 2), 0.5)
    # direct 0.5 each; corrections 2*(1-0.5)=1 and 2*(0-0.5)=-1
    assert doubly_robust(target, logged, q) == pytest.approx(0.5)
    assert doubly_robust(target, logged, np.array([[1.0, 0.0], [0.0, 0.0]])) == pytest.approx(0.5)


def test_ips_and_dr_are_unbiased_over_many_uniform_logs() -> None:
    x, rewards = contextual_problem(200)
    target = one_hot(np.where(x[:, 1] > 0, 0, 2), 3)
    truth = true_value(target, rewards)
    rng = np.random.default_rng(5)
    model = reward_model(x, log_uniform(rewards, rng), 3)
    q = predict_rewards(model, x)
    ips_est, dr_est = [], []
    for _ in range(300):
        logged = log_uniform(rewards, rng)
        ips_est.append(ips(target, logged))
        dr_est.append(doubly_robust(target, logged, q))
    assert np.mean(ips_est) == pytest.approx(truth, abs=0.03)
    assert np.mean(dr_est) == pytest.approx(truth, abs=0.03)
    assert np.std(dr_est) < np.std(ips_est)


def test_family_rule_picks_best_reward_arm_per_family() -> None:
    data = RouterData(
        task_ids=["a", "b", "c", "d"],
        families=np.array(["gsm8k", "gsm8k", "spider", "spider"]),
        splits=np.array(["train"] * 4),
        prompts=["", "", "", ""],
        scores=np.array([[1, 1, 1], [1, 1, 1], [0, 0, 1], [0, 1, 1]], dtype=float),
        costs=np.array([[1, 2, 10]] * 4, dtype=float),
    )
    rule = family_rule(data, RewardSpec(lam=0.3, cost_ref=10.0))
    assert rule == {"gsm8k": "cheap", "spider": "strong"}
    assert apply_rule(rule, data).tolist() == [0, 0, 2, 2]
