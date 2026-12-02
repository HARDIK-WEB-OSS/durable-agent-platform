"""Task features for the router: handcrafted counts plus a PCA-reduced text embedding.

Scaling and PCA live inside an sklearn ColumnTransformer, so they are fit only on whatever
rows the caller fits on (the training rows, or the training folds inside cross-validation).
Nothing learned from validation or test rows leaks into the features.
"""

import hashlib
import math
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dap.llm.embeddings import EMBEDDING_DIM, OllamaEmbedder
from dap.router.data import FAMILIES

# nomic-embed-text's prefix for classification-style inputs
CLASSIFICATION_PREFIX = "classification: "

NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
WORD = re.compile(r"[A-Za-z']+")
MATH_WORDS = frozenset(
    [
        "percent",
        "%",
        "half",
        "twice",
        "third",
        "quarter",
        "ratio",
        "average",
        "total",
        "each",
        "per",
        "remaining",
        "rest",
        "left",
        "more",
        "less",
        "fewer",
        "times",
        "profit",
        "discount",
        "interest",
        "rate",
    ]
)
CODE_WORDS = frozenset(
    [
        "string",
        "list",
        "tuple",
        "array",
        "dictionary",
        "dict",
        "matrix",
        "sort",
        "sorted",
        "sum",
        "count",
        "maximum",
        "minimum",
        "recursion",
        "regex",
        "bit",
        "binary",
        "substring",
        "element",
        "elements",
        "index",
        "sequence",
        "characters",
    ]
)
SQL_WORDS = frozenset(
    [
        "count",
        "number",
        "average",
        "maximum",
        "minimum",
        "most",
        "least",
        "order",
        "descending",
        "ascending",
        "each",
        "all",
        "distinct",
        "both",
        "not",
        "than",
        "between",
        "without",
        "different",
        "sorted",
        "largest",
        "smallest",
    ]
)

HAND_FEATURES: tuple[str, ...] = (
    *(f"family_{f}" for f in FAMILIES),
    "log_chars",
    "log_words",
    "numbers",
    "sentences",
    "math_words",
    "code_words",
    "sql_words",
)


def question(prompt: str) -> str:
    """The task-specific text: the prompt's first paragraph, before the fixed instructions."""
    return prompt.split("\n\n", 1)[0].strip()


def handcrafted(family: str, prompt: str) -> list[float]:
    q = question(prompt)
    words = [w.lower() for w in WORD.findall(q)]
    tokens = set(words) | ({"%"} if "%" in q else set())
    return [
        *(float(family == f) for f in FAMILIES),
        math.log1p(len(q)),
        math.log1p(len(words)),
        float(len(NUMBER.findall(q))),
        float(max(1, len(re.findall(r"[.?!](?:\s|$)", q)))),
        float(len(tokens & MATH_WORDS)),
        float(len(tokens & CODE_WORDS)),
        float(len(tokens & SQL_WORDS)),
    ]


def hand_matrix(families: Sequence[str], prompts: Sequence[str]) -> NDArray[np.float64]:
    rows = [handcrafted(f, p) for f, p in zip(families, prompts, strict=True)]
    return np.array(rows, dtype=np.float64).reshape(len(rows), len(HAND_FEATURES))


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_cache(path: Path) -> dict[str, NDArray[np.float64]]:
    if not path.exists():
        return {}
    with np.load(path) as f:
        return {str(k): v for k, v in zip(f["keys"], f["vectors"], strict=True)}


def save_cache(path: Path, cache: dict[str, NDArray[np.float64]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted(cache)
    vectors = np.array([cache[k] for k in keys]).reshape(len(keys), EMBEDDING_DIM)
    np.savez_compressed(path, keys=np.array(keys), vectors=vectors)


async def embed_prompts(
    prompts: Sequence[str], cache_path: Path, embedder: OllamaEmbedder | None = None
) -> NDArray[np.float64]:
    """Embed each prompt's question, reusing vectors cached by text hash."""
    cache = load_cache(cache_path)
    texts = [question(p) for p in prompts]
    missing = sorted({text_hash(t): t for t in texts if text_hash(t) not in cache}.items())
    if missing:
        embedder = embedder or OllamaEmbedder()
        for start in range(0, len(missing), 32):
            batch = missing[start : start + 32]
            vectors = await embedder.embed([CLASSIFICATION_PREFIX + t for _, t in batch])
            cache.update({k: np.array(v) for (k, _), v in zip(batch, vectors, strict=True)})
        save_cache(cache_path, cache)
    return np.array([cache[text_hash(t)] for t in texts]).reshape(len(texts), EMBEDDING_DIM)


def feature_matrix(
    hand: NDArray[np.float64], emb: NDArray[np.float64] | None
) -> NDArray[np.float64]:
    return hand if emb is None else np.hstack([hand, emb])


def feature_transformer(n_hand: int, n_pca: int) -> ColumnTransformer:
    """Scale the handcrafted columns; PCA-reduce then scale the embedding columns (if any)."""
    parts: list[tuple[str, object, list[int] | slice]] = [
        ("hand", StandardScaler(), list(range(n_hand)))
    ]
    if n_pca > 0:
        emb = Pipeline(
            [("pca", PCA(n_components=n_pca, random_state=0)), ("scale", StandardScaler())]
        )
        parts.append(("emb", emb, slice(n_hand, None)))
    return ColumnTransformer(parts)
