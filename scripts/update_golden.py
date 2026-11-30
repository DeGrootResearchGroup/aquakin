"""Rewrite the recorded numbers of shipped models and benchmark plants.

Run this only when a change is *meant* to move the numbers (a corrected
parameter, a fixed rate expression, a better solver). The files under
``tests/golden/`` then change, the diff shows which numbers moved and by how
much, and the pull request needs the owner's ``numbers-changed-approved`` label
before ``test integrity`` passes (see ``tests/golden_numbers.py``).

Usage::

    python scripts/update_golden.py asm1 bsm1   # just these
    python scripts/update_golden.py --all       # every shipped model and plant
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from tests import golden_numbers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("names", nargs="*", help="shipped model or benchmark plant names")
    parser.add_argument("--all", action="store_true", help="every shipped model and plant")
    args = parser.parse_args(argv)
    known = [*golden_numbers.shipped_model_names(), *golden_numbers.PLANTS]
    names = known if args.all else args.names
    unknown = sorted(set(names) - set(known))
    if not names or unknown:
        print(f"Name shipped models or plants ({', '.join(known)}), or pass --all."
              + (f" Unknown: {', '.join(unknown)}." if unknown else ""))  # fmt: skip
        return 2
    for name in names:
        path = golden_numbers.write(name, golden_numbers.values(name))
        print(f"wrote {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
