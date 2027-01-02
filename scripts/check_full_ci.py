"""Refuse a pull request that changes convergence-sensitive code without ``full-ci``.

The fast gate runs only the fast tier. The solves that show a changed
integrator, adjoint, steady-state solver, recycle resolution, calibration
objective, chemistry solver, mass-balance kernel or model stoichiometry going
wrong are ``slow``, ``validation`` and ``heavy`` tests, and on a pull request
they run only under the ``full-ci`` label. Without it, such a change is first
tested on ``main``, after it has merged.

Reads the pull request's changed paths, one per line, on standard input, or,
with ``--base``, the paths the branch changed since it left that ref (its
uncommitted and untracked files included). Exits 1, naming the paths, when one
matches :data:`CONVERGENCE_SENSITIVE` and ``--labelled`` (the pull request
carries ``full-ci``) is not given. Exits 2 when it reads no path: a change
always has one, so an empty list is a listing that failed or was never piped
in, and it must not read as "full-ci not required".

Usage::

    gh api repos/{owner}/{repo}/pulls/{n}/files --paginate --jq '.[].filename' \\
        | python scripts/check_full_ci.py [--labelled]
    python scripts/check_full_ci.py --base origin/main    # a local branch
"""

from __future__ import annotations

import argparse
import sys
from fnmatch import fnmatchcase

from _test_changes import git, merge_base

#: The code whose regressions only the full CI catches. ``*`` matches across
#: ``/``, so ``aquakin/models/*`` covers the whole directory.
CONVERGENCE_SENSITIVE = (
    # Integrators and adjoints.
    "aquakin/integrate/_solver.py",
    "aquakin/integrate/discrete_adjoint.py",
    "aquakin/integrate/forward_sensitivity.py",
    "aquakin/integrate/forward_solve.py",
    "aquakin/integrate/_simultaneous_corrector.py",
    "aquakin/integrate/colored_jacobian.py",
    # The shared 1-D finite-volume core and the operators built on it: a change
    # here moves a discretization's order of accuracy.
    "aquakin/integrate/finite_volume.py",
    "aquakin/integrate/biofilm.py",
    "aquakin/integrate/biofilm_growth.py",
    "aquakin/integrate/dispersed_flow.py",
    # The PTC steady-state solver, the continuation drivers, and the check that
    # decides whether what they found is ``converged``.
    "aquakin/integrate/steady.py",
    "aquakin/integrate/steady_check.py",
    "aquakin/plant/steady.py",
    "aquakin/plant/steady_check.py",
    "aquakin/plant/steady_solve.py",
    # Plant assembly, recycle resolution and the dynamic solve.
    "aquakin/plant/plant.py",
    "aquakin/plant/recycle.py",
    "aquakin/plant/dynamic_solve.py",
    "aquakin/plant/colored.py",
    # The calibration objective, its scaling and the optimizer.
    "aquakin/integrate/calibrate.py",
    "aquakin/integrate/calibration/*",
    "aquakin/plant/calibrate.py",
    # What differentiates plant solves, and the search for an experiment's design.
    "aquakin/plant/sensitivity*.py",
    "aquakin/plant/identifiability.py",
    "aquakin/integrate/experiment_design.py",
    # What every rate evaluation and plant solve reads.
    "aquakin/core/compiler.py",
    "aquakin/core/conditions.py",
    "aquakin/plant/influent.py",
    # The pH and precipitation solvers.
    "aquakin/core/ph_solver.py",
    "aquakin/core/speciation.py",
    "aquakin/core/precipitation*.py",
    # The metric and mass-balance kernels.
    "aquakin/plant/balance.py",
    "aquakin/plant/metrics.py",
    # Model stoichiometry.
    "aquakin/models/*",
)


def sensitive(paths):
    """
    The paths that match :data:`CONVERGENCE_SENSITIVE`.

    Parameters
    ----------
    paths : iterable of str
        Repository-relative paths, as git and the GitHub API write them.

    Returns
    -------
    list of str
        The matching paths, sorted, without duplicates.
    """
    return sorted({p for p in paths if any(fnmatchcase(p, g) for g in CONVERGENCE_SENSITIVE)})


def _changed_paths(base, stdin):
    """The changed paths: with ``base``, the branch's since it left ``base``,
    its uncommitted and untracked files included (a local check runs before the
    commit); otherwise those on ``stdin``, and none from a terminal, which would
    wait for input."""
    if base is not None:
        diff = git("diff", "--name-only", merge_base(base))
        untracked = git("ls-files", "--others", "--exclude-standard")
        return sorted({p for p in (diff + untracked).splitlines() if p})
    if stdin.isatty():
        return []
    return [line.strip() for line in stdin if line.strip()]


def main(argv=None, stdin=None):
    """Run the check; return the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--labelled", action="store_true", help="the pull request carries the full-ci label"
    )
    parser.add_argument(
        "--base",
        help="read the paths the branch changed since it left BASE (e.g. origin/main), "
        "uncommitted and untracked files included, instead of standard input",
    )
    args = parser.parse_args(argv)
    paths = _changed_paths(args.base, stdin or sys.stdin)
    if not paths:
        print(
            "Read no changed path: pipe the pull request's files in, or pass "
            "--base origin/main to read the branch's changes from git."
        )
        return 2
    hits = sensitive(paths)
    if not hits:
        print("No convergence-sensitive path changed; full-ci is not required.")
        return 0
    listing = "\n".join(f"  {p}" for p in hits)
    if args.labelled:
        print(f"full-ci is applied, as these changes require:\n{listing}")
        return 0
    print(
        "This pull request changes convergence-sensitive code, whose slow, validation "
        "and heavy tests run on a pull request only under the full-ci label:\n"
        f"{listing}\n"
        "Apply the full-ci label (CLAUDE.md, the full-ci convention). The fast gate "
        "re-runs when it is applied."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
