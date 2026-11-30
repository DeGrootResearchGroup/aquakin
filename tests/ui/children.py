"""Child processes in the UI tests: stand-in commands, and checking that a
child was discarded (``test_processes.py``, ``test_window.py``)."""

import gc
import sys
import textwrap

import pytest


@pytest.fixture(autouse=True)
def collect_at_the_end():
    """Collect after each test, so a leaked pipe warns inside it. Autouse in
    the modules that import it."""
    yield
    gc.collect()


def discarded(piped) -> bool:
    """The process has been waited for and both pipes are closed."""
    return piped.proc.returncode is not None and piped.stdin.closed and piped.stdout.closed


def script(body: str) -> list[str]:
    """A command running ``body`` (dedented) in this Python."""
    return [sys.executable, "-c", textwrap.dedent(body)]
