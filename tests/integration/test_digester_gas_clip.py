"""The reported biogas is the gas the model vents, never a flow inwards (#1891).

``adm1`` vents ``k_P * max(0, P_gas - P_atm)``. A digester cooled from 35 to
25 °C holds its headspace below atmospheric pressure for a while, and vents
nothing until the pressure recovers.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import Plant
from aquakin.plant.digester import ADM1DigesterUnit

FEED = {"X_ch": 10.0, "X_pr": 13.0, "X_li": 7.0, "X_I": 15.0, "S_IC": 0.04, "S_IN": 0.03, "S_cat": 0.04}


def _digester(adm1, T):
    plant = Plant("works", time_unit="d")
    plant.add_unit(ADM1DigesterUnit("digester", adm1, volume=3400.0, input_port_names=["in"],
                                    conditions={"T": T}))
    plant.add_influent("feed", adm1.influent(FEED, Q=180.0), to="digester.in")
    return plant


@pytest.fixture(scope="module")
def cooled(adm1):
    """``(plant, solution)`` of a warm steady digester run on at 25 °C."""
    plant = _digester(adm1, 298.15)
    times = jnp.array([0.0, 0.01, 0.02, 0.05, 0.1, 0.5])
    return plant, plant.solve(t_span=(0.0, 0.5), t_eval=times,
                              y0=_digester(adm1, 308.15).steady_state().state)


def test_the_reported_gas_is_zero_exactly_when_the_model_vents_none(cooled, adm1):
    """The model's own outflow rate says when gas leaves; the report agrees."""
    plant, sol = cooled
    gas = plant.digester_gas(sol)
    params, i = adm1.default_parameters(), adm1.reaction_names.index("gas_outflow_ch4")
    fields = adm1.default_conditions().with_(T=298.15).fields
    vented = np.array([float(adm1.rates(y[: adm1.n_species], params, fields, 0)[i]) for y in sol.state])
    closed = vented == 0.0
    assert closed.any() and not closed.all()
    for reported in (np.asarray(gas.Q), np.asarray(gas.ch4)):
        assert np.all(reported[closed] == 0.0)
        assert np.all(reported[~closed] > 0.0)
