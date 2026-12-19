"""A plant solve steps onto its influent record's samples.

A record is interpolated between samples, and the step controller sees the
influent only at a step's stages. Once a plant is quiet the step grows, so a
short pulse in the record could fall inside one step with no stage in it: the
error estimate is then zero and the step is accepted, and the pulse is lost.
Every dynamic solve route now ends a step on each sample of a time-varying
record, so the pulse is integrated wherever it lies.

The plant is the one-tank CSTR on ``A -> B`` (``V = 100``, ``Q = 10``,
``k = 0.1``), started empty at its steady state and fed ``A = 1`` for
``WIDTH`` seconds from ``T_PULSE``. With ``lam = Q / V + k`` and ``D = Q / V``,
the tank ``s`` seconds after the pulse ends holds

``A = (D / lam) (1 - exp(-lam WIDTH)) exp(-lam s)``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import CSTRUnit, Plant
from aquakin.plant.influent import InfluentSeries

T_PULSE = 300.0
WIDTH = 2.0
AFTER = 5.0
T_END = 400.0
T_QUERY = T_PULSE + WIDTH + AFTER
DILUTION = 0.1
K = "simple_decay.A_to_B.k"


def _pulse_value(k):
    """The closed-form ``A(T_QUERY)``, as a function of the rate constant."""
    lam = DILUTION + k
    return DILUTION / lam * (1.0 - jnp.exp(-lam * WIDTH)) * jnp.exp(-lam * AFTER)


@pytest.fixture(scope="module")
def pulse_plant(simple_model):
    """The one-tank plant fed a ``WIDTH``-second pulse of ``A`` at ``T_PULSE``,
    and its empty steady start."""
    plant = Plant("pulse", time_unit="s")
    plant.add_unit(
        CSTRUnit(
            name="tank",
            model=simple_model,
            volume=100.0,
            input_port_names=["inlet"],
            conditions={"T": 293.15},
        )
    )
    t = [0.0, T_PULSE, T_PULSE, T_PULSE + WIDTH, T_PULSE + WIDTH, T_END]
    a = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    feed = InfluentSeries(
        t=jnp.asarray(t),
        Q=jnp.full((6,), 10.0),
        C=jnp.asarray([[ai, 0.0] for ai in a]),
        model=simple_model,
    )
    plant.add_influent("feed", feed, to="tank.inlet")
    return plant, jnp.zeros(2)


@pytest.mark.parametrize(
    "route",
    [{}, {"forward_fast": True}, {"events": [aquakin.Event(at_times=[350.0])]}],
    ids=["diffrax", "forward_fast", "events"],
)
def test_short_influent_pulse_is_not_stepped_over(pulse_plant, route):
    """Each forward route gives the closed-form response to a 2 s pulse 300 s
    into a quiet run (it used to return 0: the step spanned the pulse)."""
    plant, y0 = pulse_plant
    sol = plant.solve((0.0, T_END), t_eval=jnp.asarray([T_QUERY]), y0=y0, **route)
    # An adaptive solve at the default rtol 1e-6, held two decades above it.
    assert float(sol.C_named("tank", "A")[0]) == pytest.approx(float(_pulse_value(0.1)), rel=1e-4)


def test_stable_adjoint_gradient_through_a_short_pulse(pulse_plant):
    """The default reverse route (the discrete adjoint) steps onto the record's
    samples too: ``d A(T_QUERY) / dk`` matches the closed form."""
    plant, y0 = pulse_plant
    params = plant.default_parameters()
    i = plant.parameter_index(K)

    def response(p):
        sol = plant.solve((0.0, T_END), t_eval=jnp.asarray([T_QUERY]), params=p, y0=y0)
        return sol.C_named("tank", "A")[0]

    g = jax.grad(response)(params)
    expected = float(jax.grad(_pulse_value)(0.1))
    assert float(response(params)) == pytest.approx(float(_pulse_value(0.1)), rel=1e-4)
    assert float(g[i]) == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("corrector", ["staggered", "simultaneous"])
def test_sensitivity_through_a_short_pulse(pulse_plant, corrector):
    """``Plant.solve_sensitivity`` steps onto the record's samples with either
    corrector: ``dA(T_QUERY)/dk`` matches the closed form."""
    plant, y0 = pulse_plant
    settings = aquakin.plant.PlantSensitivitySettings(corrector=corrector)
    _, _, S = plant.solve_sensitivity(
        plant.default_parameters(),
        [K],
        t_span=(0.0, T_END),
        t_eval=jnp.asarray([T_QUERY]),
        y0=y0,
        settings=settings,
    )
    expected = float(jax.grad(_pulse_value)(0.1))
    assert float(np.asarray(S)[0, 0, 0]) == pytest.approx(expected, rel=1e-3)
