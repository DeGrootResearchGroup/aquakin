"""An open-loop tank's ``kla`` is a plant parameter, ``"<tank>.kla"``.

The single-CSTR plant of ``make_cstr_plant`` (``conftest.py``), one tank of
``A -> B`` (rate ``k [A]``), aerated on ``A`` itself: the
aeration term ``kLa (Cs - A)`` holds ``A`` towards ``Cs``. With feed ``A_in``,
dilution ``d = Q / V`` and ``D = d + k + kLa``, the steady state is::

    A = (d A_in + kLa Cs) / D,    dA/dkLa = (Cs (d + k) - d A_in) / D**2

With ``Q = 10``, ``V = 100``, ``k = 0.1``, ``A_in = 1`` and ``Cs = 4`` these
are ``A = (0.1 + 4 kLa) / (0.2 + kLa)`` and ``dA/dkLa = 0.7 / (0.2 + kLa)**2``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import Aeration, CSTRUnit
from aquakin.plant.streams import Stream

Q, V, K, A_IN, CS, KLA = 10.0, 100.0, 0.1, 1.0, 4.0, 0.3
KLA_NAME = "tank.kla"


def _a(kla):
    """The closed-form steady ``A`` of the tank."""
    d = Q / V
    return (d * A_IN + kla * CS) / (d + K + kla)


def _da_dkla(kla):
    """The closed-form ``dA/dkLa`` at the steady state."""
    d = Q / V
    return (CS * (d + K) - d * A_IN) / (d + K + kla) ** 2


@pytest.fixture
def plant(make_cstr_plant):
    """The tank at the spec's ``kla`` (see the module docstring)."""
    return make_cstr_plant(aeration=Aeration(species="A", kla=KLA, do_sat=CS))


def _tank_a(plant):
    def out(y):
        return plant.states_by_unit(y)["tank"][0]

    return out


def test_open_loop_kla_is_a_named_parameter_seeded_by_the_spec(plant):
    assert plant.parameter_names() == [
        "simple_decay.A_to_B.k",
        KLA_NAME,
        "tank.alpha",
        "tank.beta",
        "tank.do_sat",
        "tank.T",
    ]
    assert float(plant.default_parameters()[plant.parameter_index(KLA_NAME)]) == KLA


def test_signal_driven_and_unaerated_tanks_carry_no_kla_parameter(make_cstr_plant):
    closed = make_cstr_plant(aeration=Aeration(species="A", do_setpoint=2.0, do_sat=CS))
    for p in (closed, make_cstr_plant()):
        assert [n for n in p.parameter_names() if n.endswith(".kla")] == []


def test_steady_state_uses_the_kla_parameter(plant):
    """The parameter, not the spec, sets the transfer: at ``kla = 2`` (the
    spec says 0.3) the steady state is the closed form at 2."""
    params = plant.parameter_values({KLA_NAME: 2.0})
    state = plant.steady_state(params).state
    assert float(_tank_a(plant)(state)) == pytest.approx(_a(2.0), rel=1e-8)
    default = plant.steady_state(plant.default_parameters()).state
    assert float(_tank_a(plant)(default)) == pytest.approx(_a(KLA), rel=1e-8)


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_steady_state_sensitivity_to_kla_is_the_closed_form(plant, mode):
    params = plant.default_parameters()
    state = plant.steady_state(params).state
    s = plant.steady_state_sensitivity(
        params, state=state, output_fn=_tank_a(plant), wrt=[KLA_NAME], mode=mode
    )
    np.testing.assert_allclose(np.asarray(s), [[_da_dkla(KLA)]], rtol=1e-8)


def test_dynamic_solve_gradient_to_kla_is_the_closed_form(plant):
    """``jax.grad`` through ``plant.solve`` to the tank's ``kla``: the time
    constant is ``1 / D = 2`` s, so after 100 s the end state is the steady
    state and the gradient is ``dA/dkLa``."""
    idx = plant.parameter_index(KLA_NAME)
    base = plant.default_parameters()
    y0 = plant.initial_state()

    def end_a(kla):
        sol = plant.solve((0.0, 100.0), params=base.at[idx].set(kla), y0=y0, rtol=1e-10, atol=1e-12)
        return _tank_a(plant)(sol.final_state)

    assert float(jax.grad(end_a)(KLA)) == pytest.approx(_da_dkla(KLA), rel=1e-6)


def test_kla_readers_report_the_parameter(plant):
    """``kla_vector`` / ``oxygen_kla`` / ``delivered_oxygen_kla`` read the
    tank's ``kla`` from its parameters, and the spec's without them."""
    tank = plant.units["tank"]
    unit_params = plant._params_for_unit("tank", plant.parameter_values({KLA_NAME: 2.0}))
    assert float(tank.oxygen_kla(params=unit_params)) == 2.0
    assert float(tank.kla_vector(params=unit_params)[0]) == 2.0
    inputs = {"inlet": Stream(Q=jnp.asarray(Q), C=jnp.asarray([A_IN, 0.0]), model=tank.model)}
    assert float(tank.delivered_oxygen_kla(inputs, None, unit_params)) == 2.0
    assert float(tank.oxygen_kla()) == KLA


def test_stripped_gas_rides_on_the_kla_parameter(simple_model):
    """A co-stripped gas's kLa is its ratio times the oxygen kLa parameter."""
    tank = CSTRUnit(
        name="tank",
        model=simple_model,
        volume=V,
        input_port_names=["inlet"],
        conditions={"T": 293.15},
        aeration=Aeration(species="A", kla=KLA, do_sat=CS, stripped={"B": 0.5}),
    )
    unit_params = jnp.asarray([K, 2.0])
    np.testing.assert_array_equal(np.asarray(tank.kla_vector(params=unit_params)), [2.0, 1.0])
    np.testing.assert_array_equal(np.asarray(tank.kla_vector()), [KLA, 0.5 * KLA])
