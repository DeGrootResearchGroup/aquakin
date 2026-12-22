"""Shared whole-plant solves for the integration tests.

A fixture here that builds and solves a full plant must also be listed in
``_SLOW_PLANT_FIXTURES`` in ``tests/conftest.py`` (as
``tests/integration/conftest.py::<name>``), so every test using it is
deferred to the merge-only ``slow`` job.

A model-file warning (``aquakin.ModelFileWarning``) is an error here: a test
model that warns on load can take a calculation path the test was not written
for and still pass. Declare what the warning names; a test of the warning
itself catches it with ``pytest.warns``.
"""

from pathlib import Path

import jax.numpy as jnp
import pytest

import aquakin
from aquakin.plant.bsm import (
    bsm1_warm_start,
    bsm2_asm1_model,
    bsm2_constant_influent,
    bsm2_parameters,
    build_bsm1,
    build_bsm2,
    evaluate_bsm1,
)
from aquakin.plant.bsm.bsm1 import BSM1_Q_AVG
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.results import PlantSolution

_HERE = Path(__file__).parent
_MODEL_WARNINGS_ARE_ERRORS = pytest.mark.filterwarnings("error::aquakin.ModelFileWarning")


def pytest_collection_modifyitems(config, items):
    """Make a model-file warning an error in every test under this directory.

    The warnings are issued with ``stacklevel=2``, so they are attributed to the
    loader's caller, not to a module a ``filterwarnings`` module pattern could
    select: the mark goes on each item instead. It is prepended, so a test's own
    ``filterwarnings`` mark still takes precedence.
    """
    for item in items:
        if _HERE in item.path.parents:
            item.add_marker(_MODEL_WARNINGS_ARE_ERRORS, append=False)


@pytest.fixture(scope="session")
def bsm2_open_loop_10d():
    """The default open-loop BSM2 plant on the constant influent, solved for 10 d.

    One solve shared by every file that needs this plant at this operating point
    (the open-loop contrast in ``test_bsm2_control.py`` and the EQI / OCI
    evaluation in ``test_bsm2_evaluation.py``), so each worker compiles it once.
    The solve starts from the plant's default initial state and saves daily.

    Returns
    -------
    tuple
        ``(plant, sol, params)``.
    """
    asm1 = bsm2_asm1_model()
    adm1 = aquakin.load_model("adm1")
    plant = build_bsm2(asm1, adm1, do_control=False)
    plant.add_influent("feed", bsm2_constant_influent(asm1))
    params = bsm2_parameters(asm1, adm1)
    sol = plant.solve(
        (0.0, 10.0),
        t_eval=jnp.linspace(0.0, 10.0, 11),
        params=params,
        rtol=1e-4,
        atol=1e-3,
        integrator=aquakin.IntegratorConfig(max_steps=300_000),
    )
    return plant, sol, params


@pytest.fixture(scope="session")
def held_bsm1():
    """BSM1 (ideal clarifier) on a constant influent, a 'solution' that holds
    its warm-start state over one day, and its evaluation. The parameters are
    passed explicitly: a real solution comes from a solve, which lays out the
    plant's parameter vector, and coercing them does the same here."""
    asm1 = aquakin.load_model("asm1")
    plant = build_bsm1(model=asm1, use_takacs=False)
    feed = asm1.concentrations({
        "SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,
        "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0})
    plant.add_influent("feed", InfluentSeries(
        t=jnp.array([0.0, 100.0]), Q=jnp.full((2,), BSM1_Q_AVG),
        C=jnp.tile(feed, (2, 1)), model=asm1), to="inlet_mix.fresh")
    y0 = bsm1_warm_start(plant)
    t = jnp.linspace(0.0, 1.0, 5)
    sol = PlantSolution(t=t, state=jnp.tile(y0, (t.shape[0], 1)), plant=plant, params=plant.default_parameters())
    return plant, sol, evaluate_bsm1(plant, sol, plant.default_parameters())
