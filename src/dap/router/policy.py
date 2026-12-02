"""Router policies the agent runtime calls before a run's first LLM step (arm "auto").

A decision is made once per run. Training labels are per task, so the router picks the arm
for the whole run. Every decision records its policy, arm, propensity and context in
router_decisions, so the decisions can later be used for off-policy evaluation.

The runtime artifact (data/router/router_<eval>.joblib) is written by run_benchmark.py's val
stage: the classifier cascade fit on train with its frozen thresholds, and LinUCB trained on
the train stream with its frozen alpha (both for lambda = 0.3). Runtime LinUCB acts on that
frozen state; it is not updated online, because live runs have no grader to give a reward.
"""

import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import joblib
import numpy as np

from dap.db.models import JsonDict
from dap.llm.embeddings import OllamaEmbedder
from dap.router.bandits import LinUCB, argmax
from dap.router.data import ARMS
from dap.router.features import CLASSIFICATION_PREFIX, handcrafted, question

AUTO_ARM = "auto"


@dataclass(frozen=True)
class Decision:
    arm: str
    propensity: float
    policy: str
    context: JsonDict

    def as_json(self) -> JsonDict:
        return asdict(self)


class RouterPolicy(Protocol):
    @property
    def name(self) -> str: ...

    async def decide(self, task: str, run_input: JsonDict) -> Decision: ...


@dataclass(frozen=True)
class FixedPolicy:
    arm: str
    name: str = "fixed"

    async def decide(self, task: str, run_input: JsonDict) -> Decision:
        return Decision(self.arm, 1.0, self.name, {})


@dataclass
class UniformPolicy:
    """Uniform random logging policy: the cleanest data for IPS / doubly robust estimates."""

    arms: Sequence[str] = ARMS
    rng: random.Random = field(default_factory=random.Random)
    name: str = "uniform"

    async def decide(self, task: str, run_input: JsonDict) -> Decision:
        return Decision(self.rng.choice(list(self.arms)), 1.0 / len(self.arms), self.name, {})


@dataclass(frozen=True)
class Featurizer:
    """Raw router features for one live task: handcrafted counts, plus an embedding if used."""

    use_embedding: bool
    embedder: OllamaEmbedder | None

    async def raw(self, task: str, family: str | None) -> np.ndarray:
        hand = np.array(handcrafted(family or "", task))
        if not self.use_embedding:
            return hand[None, :]
        if self.embedder is None:
            raise ValueError("this router needs embeddings but no embedder is configured")
        [vector] = await self.embedder.embed([CLASSIFICATION_PREFIX + question(task)])
        return np.concatenate([hand, vector])[None, :]


@dataclass(frozen=True)
class CascadePolicy:
    models: dict[str, Any]  # "cheap" / "mid" -> fitted sklearn pipeline
    t_cheap: float
    t_mid: float
    featurizer: Featurizer
    name: str = "classifier"

    async def decide(self, task: str, run_input: JsonDict) -> Decision:
        x = await self.featurizer.raw(task, run_input.get("family"))
        p_cheap = float(self.models["cheap"].predict_proba(x)[0, 1])
        p_mid = float(self.models["mid"].predict_proba(x)[0, 1])
        arm = "cheap" if p_cheap >= self.t_cheap else "mid" if p_mid >= self.t_mid else "strong"
        context = {"p_cheap": p_cheap, "p_mid": p_mid, "family": run_input.get("family")}
        return Decision(arm, 1.0, self.name, context)


@dataclass(frozen=True)
class LinUCBPolicy:
    transformer: Any  # fitted feature transformer (scaling + PCA), fit on train
    bandit: LinUCB
    featurizer: Featurizer
    name: str = "LinUCB"

    async def decide(self, task: str, run_input: JsonDict) -> Decision:
        raw = await self.featurizer.raw(task, run_input.get("family"))
        x = np.concatenate([[1.0], np.asarray(self.transformer.transform(raw))[0]])
        ucb = self.bandit.ucb(x)
        context = {"ucb": [round(float(u), 6) for u in ucb], "family": run_input.get("family")}
        return Decision(ARMS[argmax(ucb)], 1.0, self.name, context)


def save_artifact(path: Path, artifact: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)


def load_policy(path: Path, kind: str, embedder: OllamaEmbedder | None) -> RouterPolicy:
    """Only load artifacts this project wrote: joblib files are pickles and run code on load."""
    if kind in ARMS:
        return FixedPolicy(kind)
    if kind == "uniform":
        return UniformPolicy()
    artifact = joblib.load(path)
    if kind == "classifier":
        c = artifact["classifier"]
        featurizer = Featurizer(c["n_pca"] > 0, embedder)
        return CascadePolicy(c["models"], c["t_cheap"], c["t_mid"], featurizer)
    if kind == "linucb":
        b = artifact["linucb"]
        return LinUCBPolicy(b["transformer"], b["bandit"], Featurizer(True, embedder))
    raise ValueError(f"unknown router policy {kind!r}")
