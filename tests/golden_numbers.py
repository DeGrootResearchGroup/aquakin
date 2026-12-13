"""The numbers each shipped model and benchmark plant gives, recorded and compared.

``CLAUDE.md`` makes "anything that makes a shipped model or benchmark give
different numbers" the owner's decision. This module computes those numbers;
``tests/golden/<name>.json`` records them; ``tests/integration/test_golden_numbers.py``
fails when a change moves one; ``scripts/update_golden.py`` rewrites the records
when the change is meant, and ``scripts/check_test_integrity.py`` refuses that
rewrite on a pull request until the owner applies ``numbers-changed-approved``.

What is recorded, keyed by name so a diff of the file says what moved:

- each shipped model: its rates and its net reaction term ``dCdt`` at the
  default state, parameters and conditions, and the end state of a short batch
  solve (``BATCH_T`` time units, solved at ``BATCH_RTOL`` and an ``atol`` fine
  enough for its smallest recorded species, so the integrator's own error stays
  far below the tolerance the comparison uses);
- each benchmark plant (BSM1, A2O, BSM2 under their constant influents, from
  their warm starts): its algebraic steady state, by unit and state name;
- each example project under ``aquakin/projects/``: the fingerprint of its
  flowsheet (``spec_inputs(...)["flowsheet"]``), in
  ``tests/golden/fingerprints/projects.json``. A study goes stale when that
  fingerprint moves, so a change to how a spec is read, filled or digested
  that moves it would turn every saved study stale on upgrade. The models'
  own fingerprints are left out: a model file's edit is deliberate, and what
  it does to the numbers is recorded above.

How closely a recomputed number must match (``TOLERANCE``) was measured, not
chosen: Python 3.11 with JAX 0.10 against Python 3.13 with JAX 0.12, the two
JAX versions CI runs, differ by at most 5e-8 in a rate (the precipitation
equilibrium's inner solve), 1.3e-7 in a batch end state and 2e-12 in a steady
state. Each value is compared relative to itself, with a floor of
``FLOOR`` times the largest magnitude in its vector, so a state that is zero to
within round-off does not demand a relative match.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

import aquakin

GOLDEN = Path(__file__).parent / "golden"

#: The short batch solve: its length in the model's time units, and the
#: tolerances it is solved at. 1e-8 leaves the iron-phosphate precipitation of
#: asm2d_chemp unconverged by about 1%; 1e-9 and 1e-10 agree to 4e-6.
BATCH_T = 0.1
BATCH_RTOL = 1e-9
BATCH_ATOL = 1e-11

#: Shipped models whose batch solve needs a finer ``atol`` than ``BATCH_ATOL``,
#: and why. ``atol`` bounds each species' absolute error, so a species that is
#: built up from zero but stays far below ``BATCH_ATOL`` has a value the
#: integrator does not control: it moves with any change to the step sequence.
#: The comparison bounds such a value at about ``TOLERANCE * FLOOR * scale``
#: (scale: the largest recorded magnitude), so the model's ``atol`` is set to
#: about ``BATCH_RTOL * FLOOR * scale``, three decades below that bound.
#: ``ozone_bromate``: BrO3- and BrO2- form at about 2e-14 mol/L, with a
#: comparison bound near 1e-19; at ``BATCH_ATOL`` they were 0.2-0.4% off the
#: converged value (a solve at ``rtol=1e-12, atol=1e-22``).
#: ``asm3``: SNOX falls to 3e-6 g/m3 against a scale of 745, so its bound is
#: near 4e-12, below ``BATCH_ATOL``; it was 2.8e-6 relative (2.2 bounds) off.
#: ``precipitation_metal_phosphate_bounded``: X_AlOH3 stays near 3e-10 against
#: a scale of 1.2 (a bound near 1.5e-15) and was 0.57 bounds off. 1e-16 is the
#: finest ``atol`` it solves at (1e-17 exhausts a million steps at any
#: ``rtol``); it then agrees with a solve at ``rtol=1e-10`` to 2% of its bound.
BATCH_ATOL_BY_MODEL = {
    "ozone_bromate": 1e-22,
    "asm3": 1e-15,
    "precipitation_metal_phosphate_bounded": 1e-16,
}

#: Relative tolerance per recorded quantity: about ten times the drift measured
#: between CI's two JAX versions (see the module docstring).
TOLERANCE = {"rates": 1e-6, "dCdt": 1e-6, "batch_end": 1e-6, "steady": 1e-7}
#: The absolute floor, as a fraction of a vector's largest magnitude.
FLOOR = 1e-9

#: Shipped models whose batch solve needs a non-default integrator, and why.
#: ``precipitation_metal_phosphate_bounded``: at these tolerances its dissolved
#: Fe3+ falls onto its Fe(OH)3 solubility with a rate Jacobian ~1e15, where
#: diffrax's two-iteration stage test rejects every representable step unless
#: the stages may keep iterating while they converge (issue #1354).
BATCH_INTEGRATOR = {
    "precipitation_metal_phosphate_bounded": aquakin.IntegratorConfig(persistent_newton=True),
}

#: The benchmark plants recorded alongside the models.
PLANTS = ("bsm1", "a2o", "bsm2")

#: The example projects whose flowsheet fingerprints are recorded, and where.
PROJECTS = Path(__file__).parents[1] / "aquakin" / "projects"
FINGERPRINTS = GOLDEN / "fingerprints" / "projects.json"


def shipped_model_names() -> list[str]:
    """Every shipped model, by name, sorted."""
    from aquakin.plant.catalog import shipped_models

    return [m["name"] for m in shipped_models()]


def model_values(name: str, *, batch: bool = True) -> dict:
    """The recorded quantities of the shipped model ``name``; without
    ``batch``, its rates and ``dCdt`` only, leaving out the batch solve."""
    model = aquakin.load_model(name)
    C = model.default_concentrations()
    params = model.default_parameters()
    conditions = model.default_conditions()
    rates = np.asarray(model.rates(C, params, conditions.fields, 0))
    dCdt = np.asarray(model.dCdt(C, params, conditions.fields, 0))
    species = list(model.species)
    at_start = {
        "rates": dict(zip(model.reaction_names, rates.tolist(), strict=True)),
        "dCdt": dict(zip(species, dCdt.tolist(), strict=True)),
    }
    if not batch:
        return at_start
    reactor = aquakin.BatchReactor(
        model,
        conditions,
        settings=aquakin.SolverSettings(
            rtol=BATCH_RTOL,
            atol=BATCH_ATOL_BY_MODEL.get(name, BATCH_ATOL),
            integrator=BATCH_INTEGRATOR.get(name, aquakin.IntegratorConfig()),
        ),
    )
    sol = reactor.solve(C, params=params, t_span=(0.0, BATCH_T), t_eval=jnp.asarray([BATCH_T]))
    end = np.asarray(sol.C)[-1]
    return {**at_start, "batch_end": dict(zip(species, end.tolist(), strict=True))}


def _bsm1():
    from aquakin.plant import InfluentSeries
    from aquakin.plant.bsm import bsm1_warm_start, build_bsm1
    from aquakin.plant.bsm.bsm1 import BSM1_Q_AVG

    asm1 = aquakin.load_model("asm1")
    plant = build_bsm1(model=asm1)
    # The documented BSM1 average inlet (Table 5.1); species not named are zero.
    feed = {"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,
            "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}  # fmt: skip
    plant.add_influent(
        "feed", InfluentSeries.constant(asm1, Q=BSM1_Q_AVG, **feed), to="inlet_mix.fresh"
    )
    return plant, bsm1_warm_start(plant), None


def _a2o():
    from aquakin.plant import a2o_influent, a2o_warm_start, build_a2o

    asm2d = aquakin.load_model("asm2d")
    plant = build_a2o(asm2d)
    plant.add_influent("feed", a2o_influent(asm2d))
    return plant, a2o_warm_start(plant), None


def _bsm2():
    from aquakin.plant.bsm import bsm2_warm_start, build_bsm2
    from aquakin.plant.bsm.bsm2 import (
        BSM2_CONSTANT_INFLUENT_T,
        bsm2_asm1_model,
        bsm2_constant_influent,
        bsm2_parameters,
    )

    asm1, adm1 = bsm2_asm1_model(), aquakin.load_model("adm1")
    plant = build_bsm2(asm1_model=asm1, adm1_model=adm1)
    plant.add_influent("feed", bsm2_constant_influent(asm1, T=BSM2_CONSTANT_INFLUENT_T))
    return plant, bsm2_warm_start(plant), bsm2_parameters(asm1, adm1)


_BUILDERS = {"bsm1": _bsm1, "a2o": _a2o, "bsm2": _bsm2}


def plant_values(name: str) -> dict:
    """The recorded steady state of the benchmark plant ``name``."""
    plant, y0, params = _BUILDERS[name]()
    result = plant.steady_state(params=params, y0=y0)
    if not result.converged:
        raise RuntimeError(f"the {name} steady state did not converge; nothing to record")
    return {"steady": plant.named_state(result.state)}


def values(name: str) -> dict:
    """The recorded quantities of ``name``, a shipped model or a benchmark plant."""
    return plant_values(name) if name in PLANTS else model_values(name)


def project_fingerprints() -> dict[str, str]:
    """The flowsheet fingerprint of each example project, keyed by its folder name."""
    from aquakin.plant.spec import spec_inputs

    return {
        path.parent.name: spec_inputs(path)["flowsheet"]
        for path in sorted(PROJECTS.glob("*/flowsheet.yaml"))
    }


def write_fingerprints(data: dict[str, str]) -> Path:
    """Write the example projects' flowsheet fingerprints, one per line."""
    FINGERPRINTS.parent.mkdir(exist_ok=True)
    FINGERPRINTS.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    return FINGERPRINTS


def record_path(name: str) -> Path:
    return GOLDEN / f"{name}.json"


def write(name: str, data: dict) -> Path:
    """Write ``data`` as ``name``'s record: sorted keys, one value per line, full precision."""
    path = record_path(name)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    return path


def read(name: str) -> dict:
    return json.loads(record_path(name).read_text())


def _flatten(tree: dict, prefix: str = "") -> dict[str, float]:
    """``{"a": {"b": 1.0}}`` -> ``{"a.b": 1.0}``."""
    flat = {}
    for key, value in tree.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, path + "."))
        else:
            flat[path] = float(value)
    return flat


def differences(recorded: dict, computed: dict) -> list[str]:
    """
    Every recorded number ``computed`` does not reproduce, with how far it moved.

    Parameters
    ----------
    recorded, computed : dict
        ``{quantity: {...: value}}``, as :func:`values` returns and the record holds.

    Returns
    -------
    list of str
        One line per value outside ``TOLERANCE[quantity]`` (relative, with a
        floor of ``FLOOR`` times the quantity's largest magnitude), and one per
        name present in only one of the two. Empty when they agree.
    """
    problems = []
    for quantity in sorted(set(recorded) | set(computed)):
        if quantity not in recorded or quantity not in computed:
            problems.append(f"{quantity}: in only one of the record and the computed values")
            continue
        old, new = _flatten(recorded[quantity]), _flatten(computed[quantity])
        for key in sorted(set(old) ^ set(new)):
            problems.append(f"{quantity}.{key}: in only one of the record and the computed values")
        shared = sorted(set(old) & set(new))
        if not shared:
            continue
        scale = max(abs(old[k]) for k in shared)
        for key in shared:
            bound = TOLERANCE[quantity] * (abs(old[key]) + FLOOR * scale)
            change = abs(new[key] - old[key])
            if change > bound:
                how = f"relative change {change / abs(old[key]):.1e}" if old[key] else f"change {change:.1e}"
                problems.append(f"{quantity}.{key}: recorded {old[key]!r}, now {new[key]!r} ({how})")
    return problems
