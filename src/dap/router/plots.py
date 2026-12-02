"""Static PNG charts for the README (matplotlib, Agg backend)."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
MUTED = "#c3c2b7"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
FIXED_ARM = "#52514e"
# One color per policy in every chart (color follows the policy, never its position).
POLICY_COLORS = {
    "classifier": SERIES[0],
    "epsilon-greedy": SERIES[1],
    "LinUCB": SERIES[2],
    "family rule": SERIES[3],
    "random": SERIES[4],
    "Thompson": SERIES[6],
}


def color_for(name: str) -> str:
    base = name.split(" (")[0]
    return FIXED_ARM if base.startswith("always-") else POLICY_COLORS.get(base, MUTED)


def merge_identical(points: Mapping[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    """Policies that land on the same point share one marker labelled 'a = b = c'."""
    groups: dict[tuple[float, float], list[str]] = {}
    for name, (x, y) in points.items():
        groups.setdefault((round(x, 12), round(y, 6)), []).append(name)
    return {" = ".join(names): xy for xy, names in groups.items()}


def styled(ax: Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=INK_2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)


def save(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cost_quality(
    path: Path,
    title: str,
    cloud: Sequence[tuple[float, float]],
    frontier: Sequence[tuple[float, float]],
    labelled: Mapping[str, tuple[float, float]],
) -> None:
    """Accuracy vs cost per task: candidate policies, their frontier, and named policies."""
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    if cloud:
        cx, cy = zip(*cloud, strict=True)
        ax.scatter(cx, cy, s=10, color=MUTED, label="candidate thresholds", zorder=1)
    if frontier:
        fx, fy = zip(*frontier, strict=True)
        ax.plot(fx, fy, color=SERIES[0], linewidth=2, label="cost-quality frontier", zorder=2)
    for name, (x, y) in merge_identical(labelled).items():
        color = color_for(name.split(" = ")[0])
        ax.scatter(
            [x], [y], s=64, color=color, edgecolor=SURFACE, linewidth=2, zorder=3, label=name
        )
        if "always-" in name:  # few, far apart: direct labels; the legend names the rest
            ax.annotate(
                name,
                (x, y),
                textcoords="offset points",
                xytext=(-4, 7),
                fontsize=7,
                color=INK,
                ha="right" if x > 0 else "left",
            )
    ax.set_xscale("symlog", linthresh=1e-6)
    ax.set_ylim(0, 1.02)
    styled(ax, title, "cost per task (USD, symlog scale)", "accuracy")
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    save(fig, path)


def calibration(
    path: Path, curves: Mapping[str, tuple[NDArray[np.float64], NDArray[np.float64]]]
) -> None:
    """Reliability diagram: fraction that actually passed vs mean predicted probability."""
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1, label="perfect calibration")
    for i, (name, (frac, mean)) in enumerate(curves.items()):
        ax.plot(mean, frac, color=SERIES[i], linewidth=2, marker="o", markersize=5, label=name)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    styled(ax, "Calibration (5-fold out-of-fold, train)", "predicted P(pass)", "observed pass rate")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    save(fig, path)


def regret(path: Path, curves: Mapping[str, NDArray[np.float64]], title: str) -> None:
    """Cumulative regret against the per-task best arm, one line per policy."""
    fig, ax = plt.subplots(figsize=(7, 4.6))
    merged: dict[str, NDArray[np.float64]] = {}
    for name, values in curves.items():
        same = next((k for k, v in merged.items() if np.allclose(v, values)), None)
        if same is None:
            merged[name] = values
        else:
            merged[f"{same} = {name}"] = merged.pop(same)
    for name, values in merged.items():
        ax.plot(
            np.arange(1, len(values) + 1),
            values,
            color=color_for(name.split(" = ")[0]),
            linewidth=2,
            label=name,
        )
    styled(ax, title, "decisions", "cumulative regret (reward)")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    save(fig, path)
