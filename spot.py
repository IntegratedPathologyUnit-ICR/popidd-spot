"""Deprecated, kept for one release: use the `popidd-spot` command instead.

    uv run panel serve spot.py          ->  uv run popidd-spot
    uv run python spot.py [options]     ->  uv run popidd-spot report [options]
"""

import runpy
import sys
from importlib.util import find_spec

if __name__ == "__main__":
    from popidd_spot.cli import main

    print("spot.py is deprecated and will be removed: use `popidd-spot report` instead.", file=sys.stderr)
    sys.exit(main(["report", *sys.argv[1:]]))
else:
    # `panel serve spot.py` runs this file once per browser session: run the app the same way, in a fresh namespace
    # (importing popidd_spot.app would share one app, imported once, between all sessions).
    print("spot.py is deprecated and will be removed: use `popidd-spot` instead.", file=sys.stderr)
    runpy.run_path(find_spec("popidd_spot.app").origin, run_name=__name__)
