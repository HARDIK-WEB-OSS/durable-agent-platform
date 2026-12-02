"""The router experiment: fit on train, tune and freeze on val, evaluate once on test.

Stage "val": cross-validate the classifiers on train, tune the cascade thresholds and bandit
hyperparameters on val for each lambda, and write every choice to a frozen JSON file.
Stage "test": read the frozen file, refit the same models on train, and score every policy on
test. Nothing in the test stage is tuned.

Bandits learn online over a stream of the training tasks (shuffled per seed) followed by the
evaluation tasks. They are scored on the evaluation part of the stream, and they keep learning
there, as they would in production. Results are averaged over seeds.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.pipeline import Pipeline

from dap.router.bandits import EpsilonGreedy, LinThompson, LinUCB, Policy
from dap.router.baselines import always, apply_rule, family_rule, uniform
from dap.router.classifier import (
    ClassifierConfig,
    CVResult,
    best_point,
    cascade,
    cross_validate,
    select_config,
    sweep,
)
from dap.router.data import ARMS, RouterData
from dap.router.features import HAND_FEATURES, feature_transformer
from dap.router.offline_eval import (
    ReplayLog,
    doubly_robust,
    ips,
    log_uniform,
    one_hot,
    predict_rewards,
    replay,
    reward_model,
    true_value,
)
from dap.router.scoring import LAMBDAS, PolicyResult, RewardSpec, reward_spec, score_choices

Matrix = NDArray[np.float64]
Choices = NDArray[np.int64]

SEEDS = tuple(range(20))
PCA_SIZES = (0, 8, 16)
CS = (0.1, 1.0)
BANDIT_PCA = 8
BANDIT_GRID: dict[str, tuple[float, ...]] = {
    "epsilon-greedy": (0.05, 0.1, 0.2),
    "LinUCB": (0.1, 0.3, 1.0),
    "Thompson": (0.05, 0.1, 0.3),
}
OPE_LOGS = 200


def make_bandit(kind: str, param: float, dim: int) -> Policy:
    n = len(ARMS)
    if kind == "epsilon-greedy":
        return EpsilonGreedy(n, dim, epsilon=param)
    if kind == "LinUCB":
        return LinUCB(n, dim, alpha=param)
    if kind == "Thompson":
        return LinThompson(n, dim, v=param)
    raise ValueError(f"unknown bandit {kind!r}")


def context_transformer(raw_train: Matrix) -> Any:
    """Scaling + PCA(embedding) for bandit contexts, fit on train rows only."""
    return feature_transformer(len(HAND_FEATURES), BANDIT_PCA).fit(raw_train)


def contexts(transformer: Any, raw: Matrix) -> Matrix:
    x = np.asarray(transformer.transform(raw), dtype=np.float64)
    return np.hstack([np.ones((len(x), 1)), x])


@dataclass(frozen=True)
class BanditRun:
    choices: Choices  # on the evaluation tasks, in their original order
    log: ReplayLog  # the whole stream: train part then evaluation part


def run_bandit(
    kind: str,
    param: float,
    x_train: Matrix,
    r_train: Matrix,
    x_eval: Matrix,
    r_eval: Matrix,
    seed: int,
) -> BanditRun:
    rng = np.random.default_rng(seed)
    train_order = rng.permutation(len(x_train))
    eval_order = rng.permutation(len(x_eval))
    x = np.vstack([x_train[train_order], x_eval[eval_order]])
    r = np.vstack([r_train[train_order], r_eval[eval_order]])
    log = replay(make_bandit(kind, param, x.shape[1]), x, r, rng)
    choices = np.empty(len(x_eval), dtype=np.int64)
    choices[eval_order] = log.arms[len(x_train) :]
    return BanditRun(choices, log)


def mean_result(name: str, results: Sequence[PolicyResult]) -> PolicyResult:
    acc = float(np.mean([r.accuracy for r in results]))
    cost = float(np.mean([r.cost_per_task for r in results]))
    return PolicyResult(
        name=name,
        accuracy=acc,
        cost_per_task=cost,
        cost_per_correct=cost / acc if acc else None,
        reward=float(np.mean([r.reward for r in results])),
        arm_share=tuple(float(v) for v in np.mean([r.arm_share for r in results], axis=0)),
    )


@dataclass(frozen=True)
class Split:
    data: RouterData
    raw: Matrix  # handcrafted + embedding columns

    def x_bandit(self, other: "Split") -> tuple[Matrix, Matrix]:
        """Bandit contexts for (self = train, other = evaluation), fit on train."""
        transformer = context_transformer(self.raw)
        return contexts(transformer, self.raw), contexts(transformer, other.raw)


def fit_classifiers(train: Split, configs: dict[str, ClassifierConfig]) -> dict[str, Pipeline]:
    return {
        label: cfg.build().fit(train.raw, train.data.scores[:, ARMS.index(label)].astype(np.int64))
        for label, cfg in configs.items()
    }


def cv_classifiers(train: Split) -> dict[str, tuple[CVResult, list[CVResult]]]:
    configs = [ClassifierConfig(len(HAND_FEATURES), p, c) for p in PCA_SIZES for c in CS]
    out = {}
    for label in ("cheap", "mid"):
        y = train.data.scores[:, ARMS.index(label)].astype(np.int64)
        results = [cross_validate(cfg, train.raw, y) for cfg in configs]
        out[label] = (select_config(results), results)
    return out


def config_json(cfg: ClassifierConfig) -> dict[str, Any]:
    return {"n_hand": cfg.n_hand, "n_pca": cfg.n_pca, "C": cfg.c}


def config_from_json(d: dict[str, Any]) -> ClassifierConfig:
    return ClassifierConfig(int(d["n_hand"]), int(d["n_pca"]), float(d["C"]))


@dataclass
class StageResult:
    tables: dict[float, list[PolicyResult]]  # lambda -> policies
    reward_std: dict[float, dict[str, float]]  # lambda -> bandit -> std of mean reward over seeds
    regret: dict[str, Matrix]  # lambda 0.3: policy -> mean cumulative regret over the stream
    decisions: list[dict[str, Any]]  # every bandit decision with its propensity
    sweep_cloud: list[tuple[float, float]]  # lambda 0.3 cascade candidates (cost, accuracy)
    targets: dict[str, Choices]  # lambda 0.3 static policies' choices, for off-policy estimates
    calibration: dict[str, tuple[Matrix, Matrix]]  # chosen classifiers' out-of-fold curves


def static_policies(
    train: Split, ev: Split, spec: RewardSpec, probs: dict[str, Matrix], t: tuple[float, float]
) -> tuple[list[PolicyResult], dict[str, Choices]]:
    choices: dict[str, Choices] = {f"always-{a}": always(ev.data, a) for a in ARMS}
    rule = family_rule(train.data, spec)
    choices["family rule"] = apply_rule(rule, ev.data)
    choices["classifier"] = cascade(probs["cheap"], probs["mid"], *t)
    results = [score_choices(name, ev.data, c, spec) for name, c in choices.items()]
    randoms = [
        score_choices("random", ev.data, uniform(ev.data, np.random.default_rng(s)), spec)
        for s in SEEDS
    ]
    return [*results[:3], mean_result("random", randoms), *results[3:]], choices


def bandit_policies(
    train: Split,
    ev: Split,
    spec: RewardSpec,
    params: dict[str, float],
    keep_logs: bool,
) -> tuple[list[PolicyResult], dict[str, float], dict[str, Matrix], list[dict[str, Any]]]:
    x_train, x_eval = train.x_bandit(ev)
    r_train = spec.rewards(train.data.scores, train.data.costs)
    r_eval = spec.rewards(ev.data.scores, ev.data.costs)
    results, stds, regret, decisions = [], {}, {}, []
    for kind, param in params.items():
        runs = [run_bandit(kind, param, x_train, r_train, x_eval, r_eval, s) for s in SEEDS]
        per_seed = [score_choices(kind, ev.data, run.choices, spec) for run in runs]
        results.append(mean_result(f"{kind} ({param:g})", per_seed))
        stds[kind] = float(np.std([r.reward for r in per_seed]))
        regret[kind] = np.mean([np.cumsum(run.log.regret) for run in runs], axis=0)
        if keep_logs:
            for seed, run in zip(SEEDS, runs, strict=True):
                decisions += [
                    {
                        "policy": kind,
                        "param": param,
                        "seed": seed,
                        "t": t,
                        "arm": ARMS[int(a)],
                        "propensity": float(p),
                        "reward": float(r),
                    }
                    for t, (a, p, r) in enumerate(
                        zip(run.log.arms, run.log.propensities, run.log.rewards, strict=True)
                    )
                ]
    return results, stds, regret, decisions


def tune_bandits(train: Split, ev: Split, spec: RewardSpec) -> dict[str, float]:
    best = {}
    for kind, grid in BANDIT_GRID.items():
        scores = {
            p: bandit_policies(train, ev, spec, {kind: p}, keep_logs=False)[0][0].reward
            for p in grid
        }
        best[kind] = max(grid, key=lambda p: (round(scores[p], 6), -p))
    return best


def static_regret(
    train: Split, ev: Split, spec: RewardSpec, choices: dict[str, Choices]
) -> dict[str, Matrix]:
    """Regret of fixed policies on the same stream (train part then evaluation part)."""
    rewards = np.vstack(
        [
            spec.rewards(train.data.scores, train.data.costs),
            spec.rewards(ev.data.scores, ev.data.costs),
        ]
    )
    best = rewards.max(axis=1)
    rule = family_rule(train.data, spec)
    stream_rule = np.concatenate([apply_rule(rule, train.data), choices["family rule"]])
    out = {"family rule": np.cumsum(best - rewards[np.arange(len(rewards)), stream_rule])}
    out["random"] = np.cumsum(best - rewards.mean(axis=1))
    strong = ARMS.index("strong")
    out["always-strong"] = np.cumsum(best - rewards[:, strong])
    return out


def run_stage(
    train: Split,
    ev: Split,
    given: dict[str, Any] | None,
) -> tuple[StageResult, dict[str, Any]]:
    """given=None tunes on ev (validation) and returns the frozen choices; else applies them."""
    tuning = given is None
    frozen: dict[str, Any]
    if given is None:
        cv = cv_classifiers(train)
        configs = {label: chosen.config for label, (chosen, _) in cv.items()}
        frozen = {
            "classifier": {label: config_json(cfg) for label, cfg in configs.items()},
            "cv": {
                label: [
                    {"config": r.config.name, "auc": r.auc, "auc_std": r.auc_std, "brier": r.brier}
                    for r in results
                ]
                for label, (_, results) in cv.items()
            },
            "lambdas": {},
        }
    else:
        frozen = given
        configs = {k: config_from_json(v) for k, v in frozen["classifier"].items()}
    models = fit_classifiers(train, configs)
    probs = {label: m.predict_proba(ev.raw)[:, 1] for label, m in models.items()}

    result = StageResult({}, {}, {}, [], [], {}, {})
    if tuning:
        result.calibration = {f"P({k} passes)": c.calibration for k, (c, _) in cv.items()}
    for lam in LAMBDAS:
        spec = reward_spec(train.data, lam)
        key = str(lam)
        if tuning:
            points = sweep(probs["cheap"], probs["mid"], ev.data, spec)
            best = best_point(points)
            frozen["lambdas"][key] = {
                "cost_ref": spec.cost_ref,
                "t_cheap": best.t_cheap,
                "t_mid": best.t_mid,
                "family_rule": family_rule(train.data, spec),
                "bandits": tune_bandits(train, ev, spec),
            }
            if lam == 0.3:
                result.sweep_cloud = [(p.result.cost_per_task, p.result.accuracy) for p in points]
        chosen = frozen["lambdas"][key]
        statics, choices = static_policies(
            train, ev, spec, probs, (chosen["t_cheap"], chosen["t_mid"])
        )
        bandits, stds, regret, decisions = bandit_policies(
            train, ev, spec, chosen["bandits"], keep_logs=lam == 0.3
        )
        result.tables[lam] = [*statics, *bandits]
        result.reward_std[lam] = stds
        if lam == 0.3:
            result.regret = {**regret, **static_regret(train, ev, spec, choices)}
            result.decisions = decisions
            result.targets = {k: choices[k] for k in ("always-mid", "family rule", "classifier")}
    return result, frozen


@dataclass(frozen=True)
class OPEResult:
    policy: str
    truth: float
    ips_mean: float
    ips_std: float
    dr_mean: float
    dr_std: float


def off_policy_study(
    train: Split, ev: Split, spec: RewardSpec, targets: dict[str, Choices]
) -> list[OPEResult]:
    """Estimate each target policy's value on ev from uniform-random logs, vs the true value.

    The DR reward model is fit on a uniform log of the *training* tasks, so it never sees the
    evaluation rewards it is used to correct.
    """
    x_train, x_eval = train.x_bandit(ev)
    r_train = spec.rewards(train.data.scores, train.data.costs)
    r_eval = spec.rewards(ev.data.scores, ev.data.costs)
    rng = np.random.default_rng(2026)
    q = predict_rewards(reward_model(x_train, log_uniform(r_train, rng), len(ARMS)), x_eval)
    logs = [log_uniform(r_eval, rng) for _ in range(OPE_LOGS)]
    out = []
    for name, choices in targets.items():
        target = one_hot(choices, len(ARMS))
        ips_est = [ips(target, log) for log in logs]
        dr_est = [doubly_robust(target, log, q) for log in logs]
        out.append(
            OPEResult(
                name,
                true_value(target, r_eval),
                float(np.mean(ips_est)),
                float(np.std(ips_est)),
                float(np.mean(dr_est)),
                float(np.std(dr_est)),
            )
        )
    return out


def runtime_artifact(train: Split, frozen: dict[str, Any], lam: float = 0.3) -> dict[str, Any]:
    """What the agent runtime needs to route live runs (see router/policy.py)."""
    chosen = frozen["lambdas"][str(lam)]
    configs = {k: config_from_json(v) for k, v in frozen["classifier"].items()}
    transformer = context_transformer(train.raw)
    x = contexts(transformer, train.raw)
    rewards = reward_spec(train.data, lam).rewards(train.data.scores, train.data.costs)
    bandit = make_bandit("LinUCB", chosen["bandits"]["LinUCB"], x.shape[1])
    replay(bandit, x, rewards, np.random.default_rng(0))
    return {
        "lambda": lam,
        "classifier": {
            "models": fit_classifiers(train, configs),
            "n_pca": max(c.n_pca for c in configs.values()),
            "t_cheap": chosen["t_cheap"],
            "t_mid": chosen["t_mid"],
        },
        "linucb": {"transformer": transformer, "bandit": bandit},
    }
