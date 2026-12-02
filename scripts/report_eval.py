"""Write the per-arm, per-family eval table (markdown) for one eval and set of splits.

uv run python scripts/report_eval.py --name v1 --splits train val --out docs/results/trainval_v1.md
"""

import argparse
import asyncio
import sys
from pathlib import Path

from dap.config import get_settings
from dap.db.session import make_engine, make_sessionmaker
from dap.evals.report import build_report, load_results, markdown
from dap.router.data import ARMS

NOTE = (
    "Accuracy, cost and latency exclude infrastructure errors (counted in `errors`). "
    "`$/task` and `$/correct` use list prices: the strong arm's provider price, and a modeled "
    "shadow price for the local arms (see README). `paid $/task` is the price-list cost of "
    "the hosted calls; this project ran on Groq's free tier and paid $0. Latency is wall time "
    "per task from first claim to finish, including tool calls and client rate-limit waits. "
    "`reasoning` is the share of output tokens that were hidden reasoning."
)


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--name", default="v1")
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    engine = make_engine(get_settings())
    try:
        results = await load_results(make_sessionmaker(engine), args.name, args.splits)
    finally:
        await engine.dispose()
    table = markdown(build_report(results, ARMS))
    text = f"Eval `{args.name}`, splits {', '.join(args.splits)}\n\n{table}\n\n{NOTE}\n"
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
