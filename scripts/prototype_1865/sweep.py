"""Count the work of each reuse setting: ``python sweep.py <case> <days> <setting>...``.

A setting is ``name=value`` pairs joined by commas over the module globals of
``_jacobian_prototype`` (``THETA=0.1,MAX_ITERATIONS=4``); ``shipped`` is the
solver as it stands without the placeholder build. Run times here include the
counting callbacks: use ``measure.py`` for timings.
"""

import os
import sys
import time

import cases
import jax
import jax.numpy as jnp

from aquakin.integrate import _jacobian_prototype as proto

FAST = bool(os.environ.get("AQ_FAST"))  # the lean loop instead of diffrax
DEFAULTS = dict(THETA=0.1, MAX_AGE=50, MAX_ITERATIONS=4, MAX_DGAMMA=0.0, RULE_G=False, AT_PREDICTOR=False)
case, days, settings = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
plant, params, y0, _ = cases.CASES[case]()
proto.COUNT, proto.STAGE_CHORD, proto.SKIP_PLACEHOLDER = True, True, True
for setting in settings:
    given = {} if setting == "shipped" else dict(p.split("=") for p in setting.split(","))
    proto.REUSE = setting != "shipped"
    for name, default in DEFAULTS.items():
        setattr(proto, name, type(default)(float(given.get(name, default))))
    plant._solve_cache.invalidate()
    proto.WORK.update(dict.fromkeys(proto.WORK, 0))
    start = time.perf_counter()
    try:
        plant.solve(
            (0.0, days),
            jnp.array([0.0, days]),
            params=params,
            y0=y0,
            rtol=1e-4,
            atol=1e-3,
            forward_fast=FAST,
        )
    except Exception as error:  # a setting that fails is a result to report
        print(case, setting, type(error).__name__)
    jax.effects_barrier()
    steps = proto.STEP_LOG[-1]
    print(
        f"{case} {setting:45s} acc={steps['num_accepted_steps']} rej={steps['num_rejected_steps']}"
        f" {proto.WORK} {time.perf_counter() - start:.0f}s",
        flush=True,
    )
