"""PROTOTYPE (#1865): private switches for the cheaper-Jacobian candidates.

Read once at import from ``AQ_JAC``, a comma-separated list; empty is the shipped
solver. Nothing here is a public option and no default changes.

- ``skip``: do not build the placeholder operator diffrax asks for before a
  step's stage loop.
"""

import os

_ON = set(filter(None, os.environ.get("AQ_JAC", "").split(",")))
SKIP_PLACEHOLDER = "skip" in _ON

#: The step counts of each checked solve, for the measurement scripts.
STEP_LOG: list = []
