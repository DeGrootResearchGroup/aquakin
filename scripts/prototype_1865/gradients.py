"""Every gradient route of one plant against central differences.

``AQ_JAC=<switches> python gradients.py <case> <days> <reference.npz> [route...]``.
The output is the sum of the end state weighted by ``1 / (|y| + 1)`` at the
reference solve; the parameters are three kinetic ones. The reference (written
when the file is missing: run that with the shipped solver) is central
differences of solves at rtol 1e-9 at two step sizes, whose disagreement is
printed as the reference's own uncertainty.
"""

import os
import sys
import time
from pathlib import Path

import cases
import jax
import jax.numpy as jnp
import numpy as np

import aquakin
from aquakin.integrate import _jacobian_prototype as proto
from aquakin.plant import PlantSensitivitySettings

case, days, where = sys.argv[1], float(sys.argv[2]), Path(sys.argv[3])
routes = sys.argv[4:]
plant, params, y0, _ = cases.CASES[case]()
model = {"bsm1": "asm1", "bsm2": "asm1", "holten": "plantwide_bio_p"}[case]
NAMES = {"asm1": ("muH", "KS", "bH"), "plantwide_bio_p": ("qh", "mu_H", "b_H")}[model]
names = [n for n in (f"{model}.{p}" for p in NAMES) if n in plant.parameter_names()]
assert len(names) == 3, [n for n in plant.parameter_names() if n.startswith(model)][:60]
index = jnp.array([plant.parameter_index(n) for n in names])
theta0 = params[index]
end = jnp.array([0.0, days])


def final(theta, rtol, **kw):
    p = params.at[index].set(theta)
    kw = {"rtol": rtol, "atol": 10 * rtol, **kw}
    return plant.solve((0.0, days), end, params=p, y0=y0, **kw).state[-1]


if not where.exists():
    y = final(theta0, 1e-9)
    w = 1.0 / (jnp.abs(y) + 1.0)
    out = {"w": w, "y": y}
    for eps in (1e-3, 3e-4):
        g = []
        for i in range(3):
            step = jnp.zeros(3).at[i].set(eps * theta0[i])
            up, down = final(theta0 + step, 1e-9) @ w, final(theta0 - step, 1e-9) @ w
            g.append(float((up - down) / (2 * eps * theta0[i])))
        out[f"g{eps}"] = np.array(g)
    np.savez(where, **out)
ref = np.load(where)
w, g_ref = jnp.asarray(ref["w"]), ref["g0.0003"]
print(case, "reference", g_ref, "own uncertainty", np.abs(ref["g0.001"] / g_ref - 1), flush=True)
D = aquakin.DifferentiationConfig


def through(mode, method, dtmax=None):
    kw = {"diff": D(mode=mode, method=method)}
    if dtmax is not None:
        kw["integrator"] = aquakin.IntegratorConfig(dtmax=dtmax)
    return lambda theta, rtol: final(theta, rtol, **kw) @ w


def forward(rtol):
    f = through("forward", "through_solve")
    return [jax.jvp(lambda t: f(t, rtol), (theta0,), (e,))[1] for e in jnp.eye(3)]


def sensitivity(corrector):
    def run(rtol):
        settings = PlantSensitivitySettings(rtol=rtol, atol=10 * rtol, corrector=corrector)
        _, _, S = plant.solve_sensitivity(
            params, names, t_span=(0.0, days), t_eval=end, y0=y0, settings=settings
        )
        return w @ S[-1]

    return run


ROUTES = {
    "forward": forward,
    "reverse": lambda r: jax.grad(lambda t: through("reverse", "through_solve", 2e-3)(t, r))(theta0),
    "stable": lambda r: jax.grad(lambda t: through("reverse", "stable")(t, r))(theta0),
    "staggered": sensitivity("staggered"),
    "simultaneous": sensitivity("simultaneous"),
}
for name in routes or ROUTES:
    for rtol in (1e-4, 1e-6):
        start = time.perf_counter()
        try:
            g = np.asarray(ROUTES[name](rtol), dtype=float).ravel()
            error = np.array2string(np.abs(g / g_ref - 1), precision=1)
        except Exception as failure:  # a route that fails is a result to report
            error = f"{type(failure).__name__}: {str(failure)[:160]}"
        took = time.perf_counter() - start
        tag = f"{os.environ.get('AQ_JAC', '') or 'shipped'}{' +G' if proto.RULE_G else ''}"
        print(f"{case} {tag:20s} {name:12s} rtol={rtol:g} relative error {error} {took:.0f}s", flush=True)
