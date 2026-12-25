"""BSM2 on one model against BSM2 on two: run the comparison and print it.

::

    python bsm2_comparison.py                 # every case, then the tables
    python bsm2_comparison.py steady dynamic  # those groups of cases
    python bsm2_comparison.py --report        # the tables of what has been run

Each case runs in its own process, with one linear-algebra thread, and writes its
figures to ``results/<case>.json``; a case already there is not run again unless
``--fresh``. ``--jobs`` runs cases side by side. The protocol is in the README.

Groups: ``steady`` (both plants, B's settings and the explaining runs, and the
other two levels), ``forward`` (both plants run 400 days from a warm start),
``dynamic`` (14 days of dry, rain and storm weather), ``settler`` (the storm with each settler layer's own
composition, whose nitrogen balance is exact), ``timing`` (always one at a
time: run it on an idle machine) and ``year``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

VARIANT_CASES = {
    "B_n_contents": ("n_contents",),
    "B_constants": ("constants",),
    "B_processes": ("processes",),
    "B_biomass_inerts": ("biomass_inerts",),
    "B_all_four": ("n_contents", "constants", "processes", "biomass_inerts"),
}
SETTING_CASES = {
    "B_ph_7.0": {"digester_ph": 7.0},
    "B_ph_7.5": {"digester_ph": 7.5},
    "B_carbon_as_SF": {"carbon_species": "SF"},
}
LEVEL_CASES = {"level_bio_p": "plantwide_bio_p", "level_nitrite": "plantwide_nitrite"}
WEATHER = ("dry", "rain", "storm")
GROUPS = {
    "steady": ["A", "B", *VARIANT_CASES, *SETTING_CASES, *LEVEL_CASES],
    "forward": ["A_forward", "B_forward"],
    "dynamic": [f"{p}_{w}" for w in WEATHER for p in "AB"],
    "settler": ["A_storm_settler", "B_storm_settler"],
    "timing": ["A_timing", "B_timing", "level_bio_p_timing", "level_nitrite_timing"],
    "year": ["A_year", "B_year"],
}
SCORED_FROM = 7.0  # d, of the 14-day influents
RUN_IN, YEAR = 91.0, 364.0  # d
FORWARD_DAYS = 400.0


def build(case):
    """The plant of a case, without its influent, and a function that gives its
    parameters once the influent is added (which adds parameters)."""
    import bsm2_plants as study

    import aquakin

    exact = {"settler_composition_mode": "per_species"} if case.endswith("_settler") else {}
    shipped, params = study.two_model_plant(**exact)
    if case.split("_")[0] == "A":
        return shipped, lambda: params
    if case in VARIANT_CASES:
        plant, values = study.variant(shipped, VARIANT_CASES[case])
        return plant, lambda: study.set_parameters(plant, values)
    if case in LEVEL_CASES:
        model = aquakin.load_model_from_file(study.CORE.with_name(f"{LEVEL_CASES[case]}.yaml"))
    else:
        model = study.load_core()
    plant = study.on_one_model(shipped, model, **SETTING_CASES.get(case, {}))
    return plant, plant.default_parameters


def feed(plant, influent):
    """Add ``influent`` (a function of the BSM2 ``asm1``) in the plant's species."""
    import bsm2_plants as study

    from aquakin.plant.bsm.bsm2 import bsm2_asm1_model

    model = plant.units["tank1"].model
    if "XB_H" in model.species_index:
        plant.add_influent("feed", influent(model))
    else:
        plant.add_influent("feed", study.influent_on(model, influent(bsm2_asm1_model())))


def start(plant):
    """The plant's warm start."""
    import bsm2_plants as study

    from aquakin.plant.bsm import bsm2_warm_start

    shipped = "XB_H" in plant.units["tank1"].model.species_index
    return bsm2_warm_start(plant) if shipped else study.warm_start(plant)


def year_influent(asm1):
    """The dry file's flow and load repeated over the run-in and the year, with a
    yearly temperature cycle of 9.5 to 20.5 degC about its mean of 15, coldest at a
    quarter of the scored year."""
    import jax.numpy as jnp
    import numpy as np

    from aquakin.plant.influent import InfluentSeries, load_bsm2_influent

    dry = load_bsm2_influent("dry", asm1)
    period = float(dry.t[-1] - dry.t[0])
    repeats = int(np.ceil((RUN_IN + YEAR) / period))
    t = np.concatenate([np.asarray(dry.t[:-1]) + k * period for k in range(repeats)])
    T = 273.15 + 15.0 - 5.5 * np.sin(2.0 * np.pi * (t - RUN_IN) / YEAR)
    return InfluentSeries(
        t=jnp.asarray(t),
        Q=jnp.tile(dry.Q[:-1], repeats),
        C=jnp.tile(dry.C[:-1], (repeats, 1)),
        model=asm1,
        T=jnp.asarray(T),
    )


def at_rest(plant, params, y):
    """A steady state as a solution over one day, for the figures and balances."""
    import jax.numpy as jnp

    from aquakin.plant.results import PlantSolution

    return PlantSolution(
        t=jnp.array([0.0, 1.0]), state=jnp.stack([y, y]), plant=plant, params=params
    )


def steady(case, tolerance=1e-9):
    """The steady state of a case on the constant influent, its plant and
    parameters, and how the solve went."""
    import bsm2_plants as study

    plant, parameters = build(case)
    feed(plant, study.constant_influent)
    params = parameters()
    began = time.perf_counter()
    result = plant.steady_state(params, y0=start(plant), tol=tolerance, max_iter=2000)
    solve = {
        "converged": bool(result.converged),
        "method": result.method,
        "iterations": None if result.iterations is None else int(result.iterations),
        "residual": float(result.residual),
        "seconds": time.perf_counter() - began,
        "states": int(result.state.size),
    }
    return plant, params, result.state, solve


def dynamic(case, influent, days, start_from, save_every):
    """A case's plant solved on ``influent`` from its own constant-influent steady
    state."""
    import jax.numpy as jnp
    import numpy as np

    import aquakin

    plant, parameters = build(case)
    feed(plant, influent)
    params = parameters()
    if case.endswith("_settler"):  # a different state, so its own steady state
        y0 = steady(case)[2]
    else:
        y0 = jnp.asarray(np.load(RESULTS / f"{case.split('_')[0]}.npy"))
    t_eval = jnp.arange(0.0, days + save_every / 2, save_every)
    began = time.perf_counter()
    solution = plant.solve(
        t_span=(0.0, days), t_eval=t_eval, params=params, y0=y0, rtol=1e-5, atol=1e-3,
        balance=True,
        integrator=aquakin.IntegratorConfig(max_steps=5_000_000),
    )  # fmt: skip
    solution.state.block_until_ready()
    return plant, params, solution, {"seconds": time.perf_counter() - began}, start_from


def _count_steps(steps):
    """Have every diffrax solve append its step counts to ``steps``."""
    import diffrax
    import jax

    solve = diffrax.diffeqsolve

    def counted(*args, **kwargs):
        solution = solve(*args, **kwargs)
        keys = ("num_accepted_steps", "num_rejected_steps")
        jax.debug.callback(lambda *n: steps.append([int(x) for x in n]),
                           *(solution.stats[k] for k in keys))  # fmt: skip
        return solution

    diffrax.diffeqsolve = counted


def clock(case):
    """A case's run times: the steady state, a right-hand side, and the 14-day dry
    influent at the comparison's tolerances and at ones ten times tighter. Each is
    compiled once and then run three times, the median reported."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    import aquakin
    from aquakin.plant.influent import load_bsm2_influent

    steps = []
    _count_steps(steps)
    base = case.removesuffix("_timing")
    plant, params, y0, solve = steady(base)

    def timed(call):
        seconds = []
        for _ in range(4):
            began = time.perf_counter()
            result = jax.block_until_ready(call())
            seconds.append(time.perf_counter() - began)
        median = float(np.median(seconds[1:]))
        return {"compile": seconds[0] - median, "run": median}, result

    out = {"states": solve["states"], "steady state": timed(
        lambda: plant.steady_state(params, y0=start(plant), tol=1e-6).state)[0]}  # fmt: skip
    plant, parameters = build(base)
    feed(plant, lambda m: load_bsm2_influent("dry", m))
    params = parameters()
    rate = jax.jit(lambda y: plant.derivative(y, params))
    many = jax.jit(lambda y: jax.lax.scan(lambda c, _: (c + 1e-12 * rate(c), None), y, None, 1000)[0])
    out["right-hand side, ms"] = timed(lambda: many(y0))[0]["run"]
    solutions = []
    for label, rtol, atol in (("14 days", 1e-5, 1e-3), ("14 days, tighter", 1e-6, 1e-4)):
        steps.clear()
        seconds, solution = timed(lambda rtol=rtol, atol=atol: plant.solve(
            t_span=(0.0, 14.0), t_eval=jnp.linspace(0.0, 14.0, 57), params=params, y0=y0,
            rtol=rtol, atol=atol, integrator=aquakin.IntegratorConfig(max_steps=5_000_000),
        ).state)  # fmt: skip
        jax.effects_barrier()
        out[label] = {**seconds, "accepted": steps[-1][0], "rejected": steps[-1][1]}
        solutions.append(np.asarray(solution))
    loose, tight = solutions
    scale = np.maximum(np.abs(tight).max(axis=0), 1e-2)
    out["largest difference between the two"] = float((np.abs(loose - tight) / scale).max())
    return out


def run(case):
    """Run one case and write its figures."""
    import jax.numpy as jnp
    import numpy as np
    from bsm2_figures import figures, periods

    import aquakin
    from aquakin.plant.influent import load_bsm2_influent

    RESULTS.mkdir(exist_ok=True)
    if case.endswith("_timing"):
        record = {"case": case, "timing": clock(case)}
        (RESULTS / f"{case}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
        return
    if case in GROUPS["steady"]:
        plant, params, y, solve = steady(case)
        np.save(RESULTS / f"{case}.npy", np.asarray(y))
        out = figures(plant, at_rest(plant, params, y), params)
    elif case.endswith("_forward"):
        import bsm2_plants as study

        plant, parameters = build(case)
        feed(plant, study.constant_influent)
        params = parameters()
        began = time.perf_counter()
        solution = plant.solve(
            t_span=(0.0, FORWARD_DAYS), t_eval=jnp.array([0.0, FORWARD_DAYS]), params=params,
            y0=start(plant), rtol=1e-6, atol=1e-4,
            integrator=aquakin.IntegratorConfig(max_steps=5_000_000),
        )  # fmt: skip
        solve = {"seconds": time.perf_counter() - began}
        y = solution.state[-1]
        at = np.load(RESULTS / f"{case[0]}.npy")
        gap = np.abs(np.asarray(y) - at) / np.maximum(np.abs(at), 1e-2)
        solve |= {"largest gap to the steady state": float(gap.max()), "state": int(gap.argmax())}
        out = figures(plant, at_rest(plant, params, y), params)
    else:
        if case.endswith("_year"):
            work = (year_influent, RUN_IN + YEAR, RUN_IN, 1.0 / 24.0)
        else:
            weather = case.split("_")[1]
            work = (lambda m: load_bsm2_influent(weather, m), 14.0, SCORED_FROM, 1.0 / 96.0)
        plant, params, solution, solve, scored = dynamic(case, *work)
        if case.endswith("_year"):
            np.save(RESULTS / f"{case}.npy", np.asarray(solution.state))
        out = figures(plant, solution, params, scored)
        if case.endswith("_year"):
            out["periods"] = periods(plant, solution, params, scored)
    record = {"case": case, "solve": solve, **out}
    (RESULTS / f"{case}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")


def load(case):
    """A case's record, or ``None`` if it has not been run."""
    path = RESULTS / f"{case}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def launch(cases, jobs):
    """Run ``cases`` in processes of their own, ``jobs`` at a time; the ones that
    failed."""
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1"}
    waiting, running, failed = list(cases), {}, []
    while waiting or running:
        while waiting and len(running) < jobs:
            case = waiting.pop(0)
            command = [sys.executable, "-W", "ignore", __file__, "--case", case]
            running[case] = subprocess.Popen(command, env=env)
        for case, process in list(running.items()):
            if process.poll() is not None:
                del running[case]
                print(f"{case}: {'done' if process.returncode == 0 else 'FAILED'}", flush=True)
                failed += [case] if process.returncode else []
        time.sleep(0.5)
    return failed


def main():
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("groups", nargs="*", help=f"groups or cases; groups: {', '.join(GROUPS)}")
    parser.add_argument("--jobs", type=int, default=1, help="cases run side by side")
    parser.add_argument("--fresh", action="store_true", help="run cases that have results again")
    parser.add_argument("--report", action="store_true", help="print the tables only")
    parser.add_argument("--case", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.case:
        run(args.case)
        return 0
    if not args.report:
        named = args.groups or list(GROUPS)
        cases = [c for g in named for c in GROUPS.get(g, [g])]
        known = [c for group in GROUPS.values() for c in group]
        if set(cases) - set(known):
            parser.error(f"unknown case(s) {sorted(set(cases) - set(known))}; choose from {known}")
        # The dynamic runs start from the steady states of A and B.
        cases.sort(key=lambda c: c not in ("A", "B"))
        cases = [c for c in cases if args.fresh or load(c) is None]
        first = [c for c in cases if c in ("A", "B")]
        rest = [c for c in cases[len(first):] if not c.endswith("_timing")]
        clocked = [c for c in cases if c.endswith("_timing")]
        failed = launch(first, args.jobs) + launch(rest, args.jobs) + launch(clocked, 1)
        if failed:
            print(f"failed: {failed}")
            return 1
    from bsm2_report import report

    report(load)
    return 0


if __name__ == "__main__":
    sys.exit(main())
