"""Accuracy and cost of one Jacobian build, coloured and by row recovery.

``python build_cost.py <case>``: times one compiled build (200 in a loop, five
repeats), and the largest error against the dense Jacobian relative to each
row's largest entry.
"""

import sys
import time

import cases
import jax
import jax.numpy as jnp
import numpy as np

from aquakin.integrate import _jacobian_prototype as proto
from aquakin.integrate.colored_jacobian import materialize_colored_jacobian

case = sys.argv[1]
plant, params, y0, _ = cases.CASES[case]()
plant.initial_state()
plant._run_one_time_guards(0.0, params, y0)
rf = plant._colored.forward_root_finder(0.0, y0, params, 1e-4, jnp.asarray(1e-3))
rhs, _ = plant._recycle.cached_rhs(jnp.asarray(0.0), plant._split_state(y0), params)
pattern = np.asarray(rf.pattern) > 0
scale = np.maximum(np.abs(np.asarray(y0)), 1e-3)


def f(y):
    return rhs(jnp.asarray(0.0), y, params)


dense = np.asarray(jax.jit(jax.jacfwd(f))(y0))
rows = np.abs(dense).max(axis=1, keepdims=True) + 1e-300


def recovery(max_row, extra=4):
    proto.MAX_ROW, proto.EXTRA_TANGENTS = max_row, extra
    return proto.RowRecovery.of(pattern, scale)


builds = {"coloured": lambda y: materialize_colored_jacobian(rf, f, y)}
widths = {"bsm2": (10**6, 48, 38), "holten": (10**6,), "bsm1": (10**6,)}[case]
for width in widths:
    r = recovery(width)
    builds[f"rows<={width if width < 10**6 else 'all'}: {r.seeds.shape[1]}+{r.wide.shape[0]}"] = (
        lambda y, r=r: r(f, y)
    )
builds["one tangent"] = lambda y: jnp.outer(jax.linearize(f, y)[1](y0), y0)
builds["right-hand side"] = lambda y: jnp.outer(f(y), y0)
for name, build in builds.items():
    J = np.asarray(jax.jit(build)(y0))
    error = np.abs((J - dense) / rows).max()

    @jax.jit
    def many(y, build=build):
        return jax.lax.fori_loop(0, 200, lambda _, z: z * (1 + 1e-14 * build(z)[0, 0]), y)

    many(y0).block_until_ready()
    times = []
    for _ in range(5):
        start = time.perf_counter()
        many(y0).block_until_ready()
        times.append((time.perf_counter() - start) * 5)  # ms per build
    print(f"{case} {name:24s} {min(times):.3f}..{max(times):.3f} ms, error {error:.1e}", flush=True)
