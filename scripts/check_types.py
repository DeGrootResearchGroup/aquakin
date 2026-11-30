"""Type checking ``aquakin``: each file's pyright errors may only decrease.

``aquakin_ui`` is type-checked clean (``[tool.pyright]`` in ``pyproject.toml``,
the ``typecheck (pyright)`` CI job). ``aquakin`` was never checked, and pyright
finds several hundred errors in it: most are annotations that do not say what
the code does (a mixin reading an attribute its host class sets, an argument
annotated ``int`` that can be ``None``), and some are real bugs (a metric that
subscripted a ``None`` when a caller left out an argument). This script holds
the line while they are fixed, as a ratchet like the ``RECORDED`` tables under
``tests/unit/``:

- a file's pyright **errors** may not exceed its entry in ``RECORDED``, and a
  file not listed may have none;
- an entry must be lowered when the file improves, and deleted at 0.

Pyright runs with the repository's configuration (basic mode, Python 3.11) and
its pinned version (the ``typecheck`` extra). Which packages are installed
changes what it can resolve, so CI installs the ``test`` extra with it, as a
development checkout does. Fix an error where the value comes from (narrow a
value that can be ``None`` on that path, correct the annotation, declare the
attribute); a ``# type: ignore`` needs a reason on the line.

Usage::

    python scripts/check_types.py                # runs pyright over aquakin
    python scripts/check_types.py --results out.json   # a saved `pyright --outputjson aquakin`
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from tests.ratchet import ratchet_problems  # noqa: E402 - needs the repository root on sys.path

#: The package checked.
PACKAGE = "aquakin"

# Pre-existing debt: file -> pyright errors. Lower an entry when you fix some;
# delete it at 0. Never raise one: fix the error instead.
RECORDED: dict[str, int] = {
    "aquakin/__main__.py": 1,
    "aquakin/core/lexer.py": 1,
    "aquakin/core/model.py": 3,
    "aquakin/core/nodes.py": 3,
    "aquakin/core/parser.py": 1,
    "aquakin/core/registry.py": 2,
    "aquakin/core/speciation.py": 14,
    "aquakin/core/vector_kernel.py": 1,
    "aquakin/integrate/_config.py": 1,
    "aquakin/integrate/_qmc.py": 3,
    "aquakin/integrate/_solution.py": 9,
    "aquakin/integrate/_solver.py": 8,
    "aquakin/integrate/batch.py": 54,
    "aquakin/integrate/biofilm.py": 32,
    "aquakin/integrate/calibrate.py": 2,
    "aquakin/integrate/calibration/criteria.py": 4,
    "aquakin/integrate/calibration/loss.py": 5,
    "aquakin/integrate/calibration/multistart.py": 15,
    "aquakin/integrate/calibration/objective.py": 5,
    "aquakin/integrate/calibration/problem.py": 12,
    "aquakin/integrate/calibration/result.py": 2,
    "aquakin/integrate/calibration/sampling.py": 12,
    "aquakin/integrate/calibration/saved.py": 1,
    "aquakin/integrate/candidate_design.py": 1,
    "aquakin/integrate/cfd.py": 22,
    "aquakin/integrate/colored_jacobian.py": 4,
    "aquakin/integrate/design.py": 1,
    "aquakin/integrate/discrete_adjoint.py": 6,
    "aquakin/integrate/dispersed_flow.py": 37,
    "aquakin/integrate/events.py": 9,
    "aquakin/integrate/experiment_design.py": 5,
    "aquakin/integrate/fisher.py": 1,
    "aquakin/integrate/fit.py": 2,
    "aquakin/integrate/forward_sensitivity.py": 3,
    "aquakin/integrate/identifiability.py": 2,
    "aquakin/integrate/particle.py": 15,
    "aquakin/integrate/pfr.py": 23,
    "aquakin/integrate/profile.py": 12,
    "aquakin/integrate/scenarios.py": 7,
    "aquakin/integrate/steady.py": 6,
    "aquakin/mcp/server.py": 1,
    "aquakin/plant/_builder_support.py": 3,
    "aquakin/plant/_constants.py": 2,
    "aquakin/plant/a2o.py": 10,
    "aquakin/plant/balance.py": 6,
    "aquakin/plant/bsm/bsm1.py": 4,
    "aquakin/plant/bsm/bsm2.py": 3,
    "aquakin/plant/bsm/evaluation.py": 7,
    "aquakin/plant/calibrate.py": 10,
    "aquakin/plant/catalog.py": 7,
    "aquakin/plant/colored.py": 8,
    "aquakin/plant/coupling.py": 1,
    "aquakin/plant/cstr.py": 20,
    "aquakin/plant/delay.py": 1,
    "aquakin/plant/design.py": 5,
    "aquakin/plant/disinfection.py": 10,
    "aquakin/plant/dynamic_solve.py": 18,
    "aquakin/plant/headspace.py": 2,
    "aquakin/plant/identifiability.py": 3,
    "aquakin/plant/ifas.py": 3,
    "aquakin/plant/influent.py": 13,
    "aquakin/plant/kinetic.py": 10,
    "aquakin/plant/metrics.py": 17,
    "aquakin/plant/model_edit.py": 1,
    "aquakin/plant/plant.py": 62,
    "aquakin/plant/posterior.py": 1,
    "aquakin/plant/primary_clarifier.py": 2,
    "aquakin/plant/recycle.py": 14,
    "aquakin/plant/results.py": 7,
    "aquakin/plant/sbr.py": 12,
    "aquakin/plant/schedule.py": 2,
    "aquakin/plant/sensitivity.py": 5,
    "aquakin/plant/settling.py": 2,
    "aquakin/plant/spec.py": 14,
    "aquakin/plant/steady_solve.py": 8,
    "aquakin/plant/storage.py": 1,
    "aquakin/plant/takacs.py": 9,
    "aquakin/plant/units.py": 1,
    "aquakin/schema/loader.py": 2,
    "aquakin/schema/model_spec.py": 8,
    "aquakin/study/reactor.py": 26,
    "aquakin/study/study.py": 6,
    "aquakin/utils/composition.py": 1,
    "aquakin/utils/units.py": 1,
}


def error_counts(report: dict, root: Path = ROOT) -> dict[str, int]:
    """
    Each file's pyright errors, from its ``--outputjson`` report.

    Parameters
    ----------
    report : dict
        The parsed output of ``pyright --outputjson``.
    root : pathlib.Path
        The repository folder the reported absolute paths are made relative to.

    Returns
    -------
    dict of str to int
        Repository-relative path -> number of diagnostics of severity
        ``error`` (warnings and information are not counted). Files without
        errors are omitted.
    """
    counts = Counter(
        Path(d["file"]).resolve().relative_to(root.resolve()).as_posix()
        for d in report["generalDiagnostics"]
        if d["severity"] == "error"
    )
    return dict(counts)


def run_pyright(root: Path = ROOT) -> dict:
    """Run pyright over ``PACKAGE`` and return its parsed JSON report.

    Pyright exits 1 when it finds errors, which is expected here; any other
    failure (pyright missing, a configuration error) has no report and raises.
    """
    run = subprocess.run(
        ["pyright", "--outputjson", PACKAGE], capture_output=True, text=True, cwd=root
    )
    if run.returncode not in (0, 1):
        raise RuntimeError(f"pyright failed (exit {run.returncode}):\n{run.stderr or run.stdout}")
    return json.loads(run.stdout)


def _too_many(path: str, now: int, allowed: int) -> str:
    return (
        f"{path} has {now} pyright errors, {now - allowed} more than its recorded "
        f"{allowed}. Run `pyright {path}` and fix what the change added: narrow a "
        "value that can be None, correct the annotation, or declare the attribute."
    )


def type_problems(counts: dict[str, int], recorded: dict[str, int]) -> list[str]:
    """Messages for files over their recorded count, or with a stale entry."""
    return ratchet_problems(
        counts, recorded, table=f"RECORDED in {Path(__file__).name}", too_many=_too_many
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--results", type=Path, help="a saved `pyright --outputjson aquakin` report (default: run it)"
    )
    args = parser.parse_args(argv)
    report = json.loads(args.results.read_text()) if args.results else run_pyright()
    counts = error_counts(report)
    print(f"{sum(counts.values())} pyright errors in {len(counts)} files of {PACKAGE}.")
    problems = type_problems(counts, RECORDED)
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
