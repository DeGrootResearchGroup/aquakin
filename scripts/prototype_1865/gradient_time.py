"""Compile and run time of one gradient: ``gradient_time.py <case> <days> <forward|stable>``."""

import os
import sys
import time

import cases
import jax
import jax.numpy as jnp

import aquakin

case, days, route = sys.argv[1], float(sys.argv[2]), sys.argv[3]
plant, params, y0, _ = cases.CASES[case]()
plant.solve((0.0, 1e-3), params=params, y0=y0, rtol=1e-4, atol=1e-3)  # concrete checks and colouring
modes = {"forward": ("forward", "through_solve"), "stable": ("reverse", "stable")}
diff = aquakin.DifferentiationConfig(mode=modes[route][0], method=modes[route][1])


def loss(p):
    sol = plant.solve(
        (0.0, days), jnp.array([0.0, days]), params=p, y0=y0, rtol=1e-4, atol=1e-3, diff=diff
    )
    return jnp.sum(sol.state[-1] / (jnp.abs(y0) + 1.0))


unit = jnp.zeros_like(params).at[0].set(1.0)
g = jax.jit(jax.grad(loss) if route == "stable" else lambda p: jax.jvp(loss, (p,), (unit,))[1])
times = []
for _ in range(4):
    start = time.perf_counter()
    value = jax.block_until_ready(g(params))
    times.append(time.perf_counter() - start)
print(
    f"{case} {route} {os.environ.get('AQ_JAC', '') or 'shipped'} first={times[0]:.0f} "
    f"run={min(times[1:]):.2f}..{max(times[1:]):.2f} g0={float(value.ravel()[0]):.6g}",
    flush=True,
)
