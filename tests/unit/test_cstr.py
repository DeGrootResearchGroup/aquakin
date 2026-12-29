"""The stirred tank's own balance, by hand: several inlets mixed by flow."""

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import CSTRUnit
from aquakin.plant.streams import Stream

VOLUME, FLOWS = 50.0, {"a": 10.0, "b": 30.0, "c": 5.0}
INLETS = {"a": [4.0, 0.0], "b": [1.0, 2.0], "c": [0.0, 8.0]}


@pytest.fixture
def tank(simple_model):
    return CSTRUnit("tank", simple_model, VOLUME, list(FLOWS), conditions={"T": 293.15})


def test_every_inlet_dilutes_the_tank_and_leaves_it(simple_model, tank):
    """Three inlets, 45 in all: ``dA/dt = (sum Q A_in - 45 A) / V - k A``, the same
    for B with the decay gained, and 45 leaves."""
    inputs = {
        name: Stream(Q=jnp.asarray(q), C=jnp.asarray(INLETS[name]), model=simple_model)
        for name, q in FLOWS.items()
    }
    state = jnp.asarray([2.0, 3.0])
    params = simple_model.default_parameters()
    k = float(params[0])
    into = sum(q * np.asarray(INLETS[name]) for name, q in FLOWS.items())
    expected = (into - 45.0 * np.asarray(state)) / VOLUME + k * 2.0 * np.array([-1.0, 1.0])
    np.testing.assert_allclose(tank.rhs(0.0, state, inputs, params), expected, rtol=1e-12)
    out = tank.compute_outputs(0.0, state, inputs, params)["out"]
    assert float(out.Q) == 45.0
    flows = tank.flow_outputs({n: jnp.asarray(q) for n, q in FLOWS.items()}, params)
    assert float(flows["out"]) == 45.0
