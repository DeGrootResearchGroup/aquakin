"""Make a script import the aquakin of the checkout it is in.

``python scripts/<name>.py`` puts ``scripts/`` first on ``sys.path``, not the
repository root, so ``import aquakin`` finds whichever aquakin is installed. With
an editable install that is the checkout the install was made from, which in a
second worktree is another branch's code: the script would run, and report on,
code other than what is in front of you. A script that imports aquakin imports
this module first::

    import _checkout  # noqa: F401 -- puts this checkout first on sys.path

    import aquakin

``tests/unit/test_scripts_import_their_checkout.py`` checks that each one does.
"""

from __future__ import annotations

import sys
from pathlib import Path

#: The repository root of this checkout.
ROOT = Path(__file__).resolve().parents[1]

# First, even when the root is already further down (an older editable install
# adds its own checkout to ``sys.path``): the first match is the one imported.
sys.path.insert(0, str(ROOT))
