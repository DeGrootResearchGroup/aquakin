"""The scripts under ``scripts/`` import the aquakin of their own checkout.

``python scripts/<name>.py`` puts ``scripts/`` first on ``sys.path``, so without
``scripts/_checkout.py`` an ``import aquakin`` finds the installed package; with
an editable install made from another worktree, that is another branch's code.
"""

import ast
import shutil
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

SCRIPTS = Path(__file__).parents[2] / "scripts"


def _imports(statements: Iterable[ast.AST]) -> list[tuple[int, str]]:
    """``(line, module)`` of each absolute import among ``statements``."""
    out = []
    for stmt in statements:
        if isinstance(stmt, ast.Import):
            out += [(stmt.lineno, alias.name) for alias in stmt.names]
        elif isinstance(stmt, ast.ImportFrom) and stmt.module and not stmt.level:
            out.append((stmt.lineno, stmt.module))
    return out


def _is_aquakin(module: str) -> bool:
    return module == "aquakin" or module.startswith("aquakin.")


def test_every_script_that_imports_aquakin_imports_its_checkout_first():
    """``_checkout`` is imported at the top of the module, before its first
    module-level aquakin import. An import inside a function (``build_mcpb``'s)
    runs later, so it only needs ``_checkout`` imported somewhere at the top."""
    wrong = []
    for path in sorted(SCRIPTS.glob("*.py")):
        tree = ast.parse(path.read_text())
        if path.name == "_checkout.py" or not any(
            _is_aquakin(m) for _, m in _imports(ast.walk(tree))
        ):
            continue
        top = _imports(tree.body)
        checkout = [line for line, m in top if m == "_checkout"]
        aquakin = [line for line, m in top if _is_aquakin(m)]
        if not checkout or (aquakin and checkout[0] > aquakin[0]):
            wrong.append(path.name)
    assert wrong == []


def test_a_script_imports_its_checkout_over_the_installed_aquakin(tmp_path):
    """Run a script in a stand-in checkout whose ``aquakin`` is a one-line
    package: it imports that one, not the aquakin this test runs under."""
    (tmp_path / "scripts").mkdir()
    shutil.copy2(SCRIPTS / "_checkout.py", tmp_path / "scripts")
    (tmp_path / "aquakin").mkdir()
    (tmp_path / "aquakin" / "__init__.py").write_text("")
    script = tmp_path / "scripts" / "where.py"
    script.write_text("import _checkout\nimport aquakin\nprint(aquakin.__file__)\n")
    out = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, check=True, cwd=tmp_path
    )
    assert Path(out.stdout.strip()).resolve() == (tmp_path / "aquakin" / "__init__.py").resolve()
