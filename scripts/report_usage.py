"""Weekly usage of the beta: counts only (no task text, no answers, no tester ids).

uv run python scripts/report_usage.py --weeks 8
"""

import argparse
import asyncio
import sys

from dap.config import get_settings
from dap.db.session import make_engine, make_sessionmaker
from dap.ops import weekly_usage


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--weeks", type=int, default=8)
    args = parser.parse_args()
    engine = make_engine(get_settings())
    try:
        async with make_sessionmaker(engine)() as session:
            rows = await weekly_usage(session, args.weeks)
    finally:
        await engine.dispose()
    print(
        "week (Mon, UTC) | runs | succeeded | failed | active testers | llm calls | "
        "list price $ | feedback"
    )
    for r in rows:
        print(
            f"{r.week:%Y-%m-%d}      | {r.runs:4} | {r.succeeded:9} | {r.failed:6} | "
            f"{r.active_testers:14} | {r.llm_calls:9} | {r.list_price_usd:12.4f} | {r.feedback:8}"
        )
    if not rows:
        print("(no tester runs in this period)")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
