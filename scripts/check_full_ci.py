"""Refuse a pull request that changes convergence-sensitive code without ``full-ci``.

The fast gate runs only the fast tier. The solves that show a changed
integrator, adjoint, steady-state solver, recycle resolution, calibration
objective, chemistry solver, mass-balance kernel or model stoichiometry going
wrong are ``slow``, ``validation`` and ``heavy`` tests, and on a pull request
they run only under the ``full-ci`` label. Without it, such a change is first
tested on ``main``, after it has merged.

Reads the pull request's changed paths, one per line, on standard input. Exits
1, naming the paths, when one matches :data:`CONVERGENCE_SENSITIVE` and
``--labelled`` (the pull request carries ``full-ci``) is not given.

Usage::

    gh api repos/{owner}/{repo}/pulls/{n}/files --paginate --jq '.[].filename' \\
        | python scripts/check_full_ci.py [--labelled]
"""

from __future__ import annotations

import argparse
import sys
from fnmatch import fnmatchcase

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
    # The PTC steady-state solver and the continuation drivers.
    "aquakin/integrate/steady.py",
    "aquakin/plant/steady.py",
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


def main(argv=None, stdin=None):
    """Run the check; return the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--labelled", action="store_true", help="the pull request carries the full-ci label"
    )
    args = parser.parse_args(argv)
    paths = [line.strip() for line in (stdin or sys.stdin) if line.strip()]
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
