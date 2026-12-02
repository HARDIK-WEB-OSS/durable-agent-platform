"""Delete everything stored for one tester id (runs, steps, events, feedback).

Dry run (counts only):   uv run python scripts/delete_tester_data.py --owner t03
Delete for real:         uv run python scripts/delete_tester_data.py --owner t03 --yes

Then remove the tester's token from API_TOKENS and restart, so no new data arrives. Database
backups that still hold the data expire on their own schedule (see docs/DEPLOY.txt, BACKUPS).
"""

import argparse
import asyncio
import sys

from dap.config import get_settings
from dap.db.session import make_engine, make_sessionmaker
from dap.ops import delete_tester_data, tester_data_counts


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--owner", required=True, help="tester id from API_TOKENS, e.g. t03")
    parser.add_argument("--yes", action="store_true", help="really delete (default: dry run)")
    args = parser.parse_args()
    engine = make_engine(get_settings())
    try:
        async with make_sessionmaker(engine).begin() as session:
            if not args.yes:
                counts = await tester_data_counts(session, args.owner)
                print(f"DRY RUN for {args.owner}: would delete {counts}. Add --yes to delete.")
                return 0
            counts = await delete_tester_data(session, args.owner)
        print(f"deleted for {args.owner}: {counts}")
    finally:
        await engine.dispose()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
