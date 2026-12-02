"""Reproduce every router table and plot in docs/results with one command.

    uv run python scripts/run_benchmark.py                      # val stage (tune, freeze)
    uv run python scripts/run_benchmark.py --stage test --final-test   # the final benchmark

Val stage: classifier CV on train, thresholds and bandit settings tuned on val, frozen into
docs/results/frozen_<name>.json. It refuses to change an existing frozen file.
Test stage: applies the frozen choices to the test split; nothing is tuned.
Inputs: the eval_results rows of --name (every arm on every task) and the task files.
"""

import argparse
import asyncio
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from dap.config import get_settings
from dap.db.session import make_engine, make_sessionmaker
from dap.evals.harness import check_splits
from dap.evals.report import build_report, load_results, markdown
from dap.router.classifier import pareto
from dap.router.data import ARMS, RouterData, load_data
from dap.router.experiment import (
    BANDIT_PCA,
    SEEDS,
    Split,
    StageResult,
    off_policy_study,
    run_stage,
    runtime_artifact,
)
from dap.router.features import embed_prompts, feature_matrix, hand_matrix
from dap.router.plots import calibration, cost_quality, regret
from dap.router.policy import save_artifact
from dap.router.scoring import LAMBDAS, PolicyResult, reward_spec

RAW_DIR = Path("data/raw")
FIXED = tuple(f"always-{a}" for a in ARMS)


def policy_table(results: list[PolicyResult], stds: dict[str, float]) -> str:
    head = "| policy | accuracy | $/task | $/correct | reward | " + " | ".join(
        f"% {a}" for a in ARMS
    )
    lines = [head + " |", "|" + "---|" * (5 + len(ARMS))]
    for r in results:
        kind = r.name.split(" (")[0]
        reward = f"{r.reward:+.3f}" + (f" ± {stds[kind]:.3f}" if kind in stds else "")
        per_correct = "n/a" if r.cost_per_correct is None else f"{r.cost_per_correct:.7f}"
        shares = " | ".join(f"{100 * s:.0f}" for s in r.arm_share)
        lines.append(
            f"| {r.name} | {r.accuracy:.1%} | {r.cost_per_task:.7f} | {per_correct} | {reward} | "
            f"{shares} |"
        )
    return "\n".join(lines)


def stage_markdown(split: str, result: StageResult, frozen: dict[str, Any]) -> str:
    parts = [
        f"# Router comparison on {split}",
        "",
        f"reward = score - lambda * cost / cost_ref, cost_ref = always-strong mean $/task on "
        f"train. Bandits: mean over {len(SEEDS)} seeds (± is the std of the mean reward); "
        "they learn online over train, then keep learning over this split. Random: mean over "
        "the same seeds. Local arms are priced with the modeled shadow price.",
    ]
    for lam in LAMBDAS:
        chosen = frozen["lambdas"][str(lam)]
        parts += [
            "",
            f"## lambda = {lam}",
            "",
            f"Frozen on val: cascade t_cheap={chosen['t_cheap']}, t_mid={chosen['t_mid']}; "
            f"family rule {chosen['family_rule']}; bandit settings {chosen['bandits']}.",
            "",
            policy_table(result.tables[lam], result.reward_std[lam]),
        ]
    return "\n".join(parts) + "\n"


def cv_markdown(frozen: dict[str, Any]) -> str:
    lines = ["# Classifier router: 5-fold CV on train", ""]
    for label, rows in frozen["cv"].items():
        chosen = frozen["classifier"][label]
        lines += [
            f"## P({label} passes)  (chosen: n_pca={chosen['n_pca']}, C={chosen['C']})",
            "",
            "| features | AUC | ± | Brier |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {r['config']} | {r['auc']:.3f} | {r['auc_std']:.3f} | {r['brier']:.3f} |"
            for r in rows
        ]
        lines.append("")
    return "\n".join(lines)


def ope_markdown(split: str, train: Split, ev: Split, result: StageResult) -> str:
    spec = reward_spec(train.data, 0.3)
    rows = off_policy_study(train, ev, spec, result.targets)
    lines = [
        f"# Off-policy estimates on {split} (lambda = 0.3)",
        "",
        "Each target policy's value estimated from 200 simulated uniform-random logs (one arm "
        "per task, propensity 1/3), compared with its true value from the full-information "
        "data. The DR reward model is a per-arm ridge regression fit on a uniform log of the "
        "train tasks.",
        "",
        "| target | true | IPS mean | IPS std | DR mean | DR std |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r.policy} | {r.truth:+.3f} | {r.ips_mean:+.3f} | {r.ips_std:.3f} | "
        f"{r.dr_mean:+.3f} | {r.dr_std:.3f} |"
        for r in rows
    ]
    return "\n".join(lines) + "\n"


def write_plots(split: str, out: Path, result: StageResult) -> None:
    table = {r.name: r for r in result.tables[0.3]}
    labelled = {name: (r.cost_per_task, r.accuracy) for name, r in table.items()}
    fixed = [labelled[n] for n in FIXED]
    cloud = result.sweep_cloud
    cost_quality(
        out / f"cost_quality_{split}.png",
        f"Routing policies on {split} (lambda 0.3): accuracy vs cost",
        cloud,
        pareto([*cloud, *fixed]) if cloud else pareto(fixed),
        labelled,
    )
    regret(
        out / f"regret_{split}.png",
        {k: v for k, v in result.regret.items()},
        f"Cumulative regret, train stream then {split} (lambda 0.3, mean over seeds)",
    )


def write_decisions(path: Path, decisions: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not decisions:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(decisions[0]))
        writer.writeheader()
        writer.writerows(decisions)


async def load(
    name: str, splits: tuple[str, ...], cache: Path
) -> tuple[RouterData, list[str], np.ndarray]:
    settings = get_settings()
    engine = make_engine(settings)
    try:
        data, dropped = await load_data(
            make_sessionmaker(engine), name, RAW_DIR, settings.sql_data_dir, splits
        )
    finally:
        await engine.dispose()
    hand = hand_matrix(list(data.families), data.prompts)
    raw = feature_matrix(hand, await embed_prompts(data.prompts, cache))
    return data, dropped, raw


async def eval_table(name: str, splits: list[str]) -> str:
    engine = make_engine(get_settings())
    try:
        results = await load_results(make_sessionmaker(engine), name, splits)
    finally:
        await engine.dispose()
    table = markdown(build_report(results, ARMS))
    return f"# Eval `{name}`, splits {', '.join(splits)}\n\n{table}\n"


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--name", default="v1")
    parser.add_argument("--stage", choices=["val", "test"], default="val")
    parser.add_argument("--final-test", action="store_true", help="allow the test split")
    parser.add_argument("--out", type=Path, default=Path("docs/results"))
    parser.add_argument("--work", type=Path, default=Path("data/router"))
    args = parser.parse_args()

    split = args.stage
    check_splits([split], args.final_test)
    splits = ("train", split)
    data, dropped, raw = await load(args.name, splits, args.work / "embeddings.npz")
    is_train = data.splits == "train"
    train = Split(data.split("train"), raw[is_train])
    ev = Split(data.split(split), raw[data.splits == split])
    print(f"tasks: train {len(train.data)}, {split} {len(ev.data)}; dropped {dropped}")
    args.out.mkdir(parents=True, exist_ok=True)
    frozen_path = args.out / f"frozen_{args.name}.json"

    if split == "val":
        result, frozen = run_stage(train, ev, None)
        frozen = {"eval": args.name, "bandit_pca": BANDIT_PCA, "dropped": dropped, **frozen}
        if frozen_path.exists() and json.loads(frozen_path.read_text()) != frozen:
            print(f"{frozen_path} exists and differs; refusing to change frozen choices")
            return 1
        frozen_path.write_text(json.dumps(frozen, indent=2), encoding="utf-8")
        (args.out / "classifier_cv.md").write_text(cv_markdown(frozen), encoding="utf-8")
        calibration(args.out / "calibration.png", result.calibration)
        save_artifact(args.work / f"router_{args.name}.joblib", runtime_artifact(train, frozen))
        table = await eval_table(args.name, ["train", "val"])
        (args.out / "eval_trainval.md").write_text(table, encoding="utf-8")
    else:
        if not frozen_path.exists():
            print(f"{frozen_path} is missing; run the val stage first")
            return 1
        frozen = json.loads(frozen_path.read_text())
        result, _ = run_stage(train, ev, frozen)
        table = await eval_table(args.name, ["test"])
        (args.out / "eval_test.md").write_text(table, encoding="utf-8")

    (args.out / f"routers_{split}.md").write_text(
        stage_markdown(split, result, frozen), encoding="utf-8"
    )
    (args.out / f"ope_{split}.md").write_text(
        ope_markdown(split, train, ev, result), encoding="utf-8"
    )
    write_plots(split, args.out, result)
    write_decisions(args.work / f"decisions_{split}.csv", result.decisions)
    print((args.out / f"routers_{split}.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
