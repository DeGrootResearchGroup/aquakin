"""Compare the default derivatives of random plants with finite differences.

    python gradient_search.py CHECK FAMILY FIRST LAST RESULTS.jsonl

``CHECK`` is ``gradient`` (a solve), ``continued`` (``dynamic_sensitivity`` on a
run continued from a saved state), ``steady`` or ``events``. Run one process per
plant (``LAST = FIRST + 1``) under a memory limit: a gradient needs 1 to 4 GB.

Finite differences are the reference, not another derivative route. Where the
right-hand side jumps at a level of the state, every route leaves out the effect
of the moving time of the jump, and they all agree on the same wrong value. The
differences are taken at a tight tolerance with two steps, 1 % and 3 % for a
solve, and what they differ by from each other counts as their error.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from random_plants import lowest_flow, make

import aquakin
from aquakin.core.time_expr import compile_time_expression
from aquakin.integrate._solver import StepBudgetError
from aquakin.plant import Plant

STEPS = np.array([1e-2, 3e-2])


def difference(f, scale=1.0):
    """The derivative of ``f`` at 0 by central differences, and its error."""
    fine, coarse = ((np.asarray(f(h)) - np.asarray(f(-h))) / (2 * h) for h in scale * STEPS)
    return fine, np.abs(fine - coarse)


def agrees(derivative, reference, error, value):
    """Whether a derivative is right to 1 %, the reference's own error, and
    1e-4 of the value it belongs to (a derivative that is 0 but for rounding)."""
    allowed = 0.01 * np.abs(reference) + 3 * error + 1e-4 * np.abs(value) + 1e-9
    return bool(np.all(np.abs(np.asarray(derivative) - reference) <= allowed))


@dataclass
class Case:
    """A random plant with a random run and a random direction to differentiate."""

    plant: Plant
    params: jnp.ndarray
    y0: jnp.ndarray
    along_params: jnp.ndarray
    along_y0: jnp.ndarray
    start: float
    length: float
    outputs: list
    batch: bool

    @classmethod
    def draw(cls, spec, tags, seed):
        plant, rng = Plant.from_spec(spec), np.random.default_rng(seed + 77)
        params, y0 = plant.default_parameters(), np.asarray(plant.initial_state())
        start = float(rng.choice([0.0, 0.0, 3.7]))
        length = float(rng.uniform(8, 16))
        free = _concentrations(plant)
        y0 = y0 * np.where(free, 10 ** rng.uniform(-0.3, 0.3, y0.size), 1.0)
        kinetic = [n.startswith("asm1.") for n in plant.parameter_names()]
        along_params = 0.1 * np.where(kinetic, rng.normal(size=len(kinetic)), 0.0)
        along_y0 = 0.1 * np.where(free, rng.normal(size=y0.size), 0.0)
        asm1 = plant.units["eff"].model
        tanks = [
            n
            for n, u in plant.units.items()
            if type(u).__name__ in ("CSTRUnit", "MBRUnit", "SBRUnit") and u.model is asm1
        ]
        inside = tanks[int(rng.integers(len(tanks)))]
        outputs = [
            ("eff", str(rng.choice(["SNH", "SNO", "XB_H", "SS"]))),
            (inside, str(rng.choice(["SNH", "XB_A", "XB_H", "SO"]))),
        ]
        batch = "sbr" in tags
        length = min(length, 6.0) if batch else length
        arrays = (params, jnp.asarray(y0), jnp.asarray(along_params), jnp.asarray(along_y0))
        return cls(plant, *arrays, start, length, outputs, batch)

    def integrator(self, rtol=1e-6, **options):
        # Every phase of a batch reactor keeps a full record of its steps for
        # the backward pass, so a large budget there runs out of memory.
        steps = (1000 if self.batch else 12000) * (1 if rtol >= 1e-6 else 5)
        return aquakin.IntegratorConfig(rtol=rtol, max_steps=steps, **options)

    def results(self, a, rtol=1e-6, forward=False, events=None, **options):
        """The outputs, each a sum over two times, a distance ``a`` along the direction."""
        end = self.start + self.length
        extra = {} if events is None else {"events": events}
        if forward:
            extra["diff"] = aquakin.DifferentiationConfig(mode="forward", method="through_solve")
        solution = self.plant.solve(
            (self.start, end),
            t_eval=jnp.asarray([self.start + 0.6 * self.length, end]),
            params=self.params * jnp.exp(a * self.along_params),
            y0=self.y0 * jnp.exp(a * self.along_y0),
            integrator=self.integrator(rtol, **options),
            **extra,
        )
        weights = jnp.asarray([0.4, 1.0])
        return jnp.stack([weights @ solution.C_named(u, s) for u, s in self.outputs])


def _concentrations(plant):
    """Which states are concentrations of a unit's species (not a volume or a flow)."""
    free = np.zeros(plant.initial_state().size, bool)
    names = plant.state_names()
    for unit, (offset, _) in plant._state_layout.items():
        model = getattr(plant.units[unit], "model", None)
        for j, name in enumerate(names.get(unit, [])):
            free[offset + j] = model is not None and name in model.species
    return free


def check_gradient(case, events=None):
    """The default reverse-mode gradient of a solve, and on a disagreement
    forward mode and the dense backward Jacobian, to tell the kinds of fault apart."""
    value = np.asarray(case.results(0.0, events=events))
    default = np.asarray(jax.jacrev(lambda a: case.results(a, events=events))(0.0))
    reference, error = difference(lambda a: case.results(a, rtol=1e-7, events=events))
    found = {"value": value, "default": default, "reference": reference, "error": error}
    found["ok"] = agrees(default, reference, error, value)
    if not found["ok"]:
        found["forward"] = jax.jacfwd(lambda a: case.results(a, forward=True, events=events))(0.0)
        found["dense"] = jax.jacrev(
            lambda a: case.results(a, events=events, colored_jacobian=False)
        )(0.0)
    return found


def check_events(case, seed):
    """As :func:`check_gradient`, with a slug that depends on a parameter and a
    flush that depends on the state, each at a random time."""
    rng, plant = np.random.default_rng(seed + 3), case.plant
    offset = plant._state_layout["r1"][0]
    species = list(plant.units["r1"].model.species)
    substrate, biomass = (offset + species.index(s) for s in ("SS", "XB_H"))
    decay = plant.parameter_index("asm1.bH")
    first, second = sorted(case.start + case.length * rng.uniform(0.1, 0.9, 2))
    events = [
        aquakin.Event(
            at_times=[float(first)],
            apply=lambda t, y, p: y.at[substrate].add(40.0 * p[decay]),
            name="slug",
        ),
        aquakin.Event(
            at_times=[float(second)],
            apply=lambda t, y, p: y.at[biomass].multiply(0.7),
            name="flush",
        ),
    ]
    return check_gradient(case, events)


def check_continued(case, seed):
    """``dynamic_sensitivity`` in both modes on a run continued from a saved state,
    by kinetic parameters and by the units' own settings."""
    plant, params, rng = case.plant, case.params, np.random.default_rng(seed + 9)
    middle = 3.0 if case.batch else float(rng.uniform(2, 6))
    end = middle + (3.0 if case.batch else float(rng.uniform(5, 9)))
    times = jnp.asarray([(middle + end) / 2, end])
    whole = plant.solve(
        (0.0, end), t_eval=jnp.asarray([middle, end]), integrator=case.integrator(1e-7)
    )

    def outputs(solution):
        columns = [solution.C_named("eff", s) for s in ("SNH", "XB_H", "SNO")]
        return jnp.stack([columns[0][-1], columns[1].mean(), columns[2][-1]])

    def rerun(p, rtol):
        return plant.solve(
            (middle, end),
            t_eval=times,
            params=p,
            y0=whole.state[0],
            integrator=case.integrator(rtol),
        )

    names = plant.parameter_names()
    wrt = [names.index("asm1." + k) for k in ("muH", "bH", "kh")]
    settings = [
        i
        for i, n in enumerate(names)
        if not n.startswith(("asm1.", "adm1.")) and float(params[i]) != 0.0
    ]
    wrt += [int(i) for i in rng.permutation(settings)[:7]]
    scale = np.asarray(params)[wrt]
    found = {"wrt": [names[i] for i in wrt], "value": outputs(rerun(params, 1e-6))}
    for mode in ("reverse", "forward"):
        matrix = plant.dynamic_sensitivity(
            params,
            wrt=wrt,
            mode=mode,
            output_fn=outputs,
            t_span=(middle, end),
            t_eval=times,
            y0=whole.state[0],
            max_steps=1000 if case.batch else 12000,
        )
        found[mode] = np.asarray(matrix) * scale
    # Small steps and a tight tolerance: a capture efficiency cannot pass 1.
    columns = [
        difference(lambda h, i=i: outputs(rerun(params.at[i].multiply(1 + h), 1e-8)), scale=0.05)
        for i in wrt
    ]
    found["reference"], found["error"] = (np.stack(c, 1) for c in zip(*columns, strict=True))
    value = np.asarray(found["value"])[:, None]
    found["ok"] = all(
        agrees(found[m], found["reference"], found["error"], value) for m in ("reverse", "forward")
    )
    return found


def _frozen(value):
    """A spec with every expression of time replaced by its value on day 20."""
    if isinstance(value, dict):
        kept = ("law", "translator")
        return {k: v if k in kept else _frozen(v) for k, v in value.items()}
    if isinstance(value, str) and re.search(r"\bt\b", value) and re.search(r"[*+(]", value):
        return float(compile_time_expression(value)(20.0))
    return value


def check_steady(spec, seed):
    """The gradient of ``steady_state`` with and without the coloured Jacobian,
    and ``steady_state_sensitivity`` in both modes, with the inputs held."""
    spec = {**spec, "units": {k: _frozen(v) for k, v in spec["units"].items()}}
    for unit in spec["units"].values():
        if unit.get("kind") == "expression_controller" and re.search(r"\bt\b", unit["law"]):
            unit["law"] = "120"
    plant, rng = Plant.from_spec(spec), np.random.default_rng(seed)
    params, kinetic = (
        plant.default_parameters(),
        [n.startswith("asm1.") for n in plant.parameter_names()],
    )
    along = 0.05 * jnp.asarray(np.where(kinetic, rng.normal(size=len(kinetic)), 0.0))
    settled = plant.run_to_steady_state(params=params, y0=plant.initial_state())
    if not settled.converged:
        return {"skipped": "no steady state"}
    offset, species = plant._state_layout["eff"][0], list(plant.units["eff"].model.species)
    at = jnp.asarray([offset + species.index(s) for s in ("SNH", "SNO", "XB_H", "SS")])

    def results(a, colored=False):
        steady = plant.steady_state(
            params=params * jnp.exp(a * along),
            y0=settled.state,
            tol=1e-9,
            colored_jacobian=colored,
        )
        return steady.state[at]

    routes = {
        "dense": jax.jacrev(results)(0.0),
        "colored": jax.jacrev(lambda a: results(a, True))(0.0),
    }
    state = plant.steady_state(params=params, y0=settled.state, tol=1e-9).state
    for mode in ("forward", "reverse"):
        matrix = plant.steady_state_sensitivity(
            params=params, state=state, output_fn=lambda y: y[at], mode=mode
        )
        routes["sensitivity_" + mode] = matrix @ (params * along)
    value = np.asarray(results(0.0))
    reference, error = difference(results, scale=0.1)
    ok = all(agrees(r, reference, error, value) for r in routes.values())
    return {"value": value, "reference": reference, "error": error, **routes, "ok": ok}


def run(check, family, seed, tables):
    """One check of one plant, as a record for the results file."""
    spec, tags = make(family, seed, Path(tables))
    record = {"check": check, "family": family, "seed": seed, "tags": tags}
    plant = Plant.from_spec(spec)
    if lowest_flow(plant) < -1e-6:
        return record | {"skipped": "a schedule asks for more water than arrives"}
    if check == "steady":
        found = {"skipped": "a batch reactor"} if "sbr" in tags else check_steady(spec, seed)
        return record | found
    case = Case.draw(spec, tags, seed)
    record |= {"states": int(case.y0.size), "outputs": case.outputs}
    if case.y0.size < plant._COLORED_MIN_STATES:
        return record | {"skipped": "too few states for the coloured Jacobian"}
    if check == "gradient":
        return record | check_gradient(case)
    return record | {"events": check_events, "continued": check_continued}[check](case, seed)


def main(check, family, first, last, results):
    with tempfile.TemporaryDirectory() as tables, open(results, "a") as out:
        for seed in range(int(first), int(last)):
            began = time.time()
            try:
                record = run(check, int(family), seed, tables)
            except StepBudgetError as error:
                record = {"check": check, "family": int(family), "seed": seed}
                record["failed"] = f"{type(error).__name__}: {error}"[:300]
            record["seconds"] = round(time.time() - began, 1)
            out.write(json.dumps(record, default=lambda x: np.asarray(x).tolist()) + "\n")
            out.flush()
            jax.clear_caches()


if __name__ == "__main__":
    main(*sys.argv[1:])
