"""Time one #1865 candidate: ``AQ_JAC=<switches> python measure.py <case> [days] [repeats]``.

Prints the compile-and-first-run time, each repeat's run time, the step counts
and the end state's digest (its weighted distance from the shipped answer is
taken by ``compare.py`` from the saved ``.npy``).
"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cases  # noqa: I001 -- puts this checkout first on sys.path

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.integrate import _solver

STEPS = []
_status = _solver.solve_status


def _counting(sol):
    jax.debug.callback(lambda *n: STEPS.append(tuple(int(v) for v in n)),
                       sol.stats["num_accepted_steps"], sol.stats["num_rejected_steps"])
    return _status(sol)


_solver.solve_status = _counting

case = sys.argv[1]
plant, params, y0, days = cases.CASES[case]()
days = float(sys.argv[2]) if len(sys.argv) > 2 else days
repeats = int(sys.argv[3]) if len(sys.argv) > 3 else 5
rtol, atol = float(os.environ.get("AQ_RTOL", "1e-4")), float(os.environ.get("AQ_ATOL", "1e-3"))
t_eval = jnp.linspace(0.0, days, 13)


def run():
    start = time.perf_counter()
    sol = plant.solve((0.0, days), t_eval, params=params, y0=y0, rtol=rtol, atol=atol)
    jax.block_until_ready(sol.state)
    return time.perf_counter() - start, sol


first, sol = run()
times = [run()[0] for _ in range(repeats)]
jax.effects_barrier()
tag = os.environ.get("AQ_JAC", "") or "shipped"
print(f"{case} n={y0.shape[0]} days={days} {tag} rule={os.environ.get('AQ_RULE', '')!r} first={first:.1f} "
      f"run={min(times or [0]):.2f}..{max(times or [0]):.2f} steps={STEPS[-1] if STEPS else None}", flush=True)
if "AQ_SAVE" in os.environ:
    np.save(os.environ["AQ_SAVE"], np.asarray(sol.state))
