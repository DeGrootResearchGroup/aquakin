"""Load a script from ``scripts/`` and build a throwaway git repository for it.

The CI checks that read a branch's history (``check_test_integrity.py``,
``check_fix_fails_on_base.py``) are tested on a small repository whose commits
are written by the test, so the answer is known by inspection.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).parents[1] / "scripts"


def load_script(name):
    """Import ``scripts/<name>.py`` as a module, with ``scripts/`` importable for its helpers."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    # Registered while it loads: a dataclass resolves its annotations by module.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class Repo:
    """A git repository in ``root`` whose commits are files written by the test."""

    def __init__(self, root):
        self.root = Path(root)
        self.git("init", "-q", "-b", "main")

    def git(self, *args):
        """The standard output of ``git <args>`` in the repository."""
        identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid"]
        return subprocess.run(
            ["git", *identity, *args], cwd=self.root, capture_output=True, text=True, check=True
        ).stdout

    def commit(self, files, message="change"):
        """Write ``files`` (path -> text, or ``None`` to delete) and commit them; the sha."""
        for path, text in files.items():
            target = self.root / path
            if text is None:
                target.unlink()
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD").strip()
