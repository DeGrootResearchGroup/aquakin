"""The sensitivity to a parameter whose value is 0 is error-controlled (#2158).

A sensitivity's absolute tolerance is the state's over the parameter's size. A
parameter at 0 has no size, and here the state never moves, so nothing else
holds the steps to the sensitivity's accuracy.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import CSTRUnit, Plant, PlantSensitivitySettings

_LINEAR = """
model: {name: supplied, version: "1.0", description: "Supply, growth and decay.", references: []}
species:
  - {name: X, description: "Organism", units: g/m3, default_concentration: 0.0}
conditions:
  - {name: T, description: "Temperature, unused", units: K, default: 293.15}
reactions:
  - name: supply
    description: "A steady supply of the organism, off by default."
    rate: "source"
    parameters: {source: {value: 0.0, units: g/m3/d}}
    stoichiometry: {X: 1}
  - name: growth
    description: "First-order growth."
    rate: "mu * [X]"
    parameters: {mu: {value: 0.9, units: 1/d}}
    stoichiometry: {X: 1}
  - name: decay
    description: "First-order decay."
    rate: "b * [X]"
    parameters: {b: {value: 0.4, units: 1/d}}
    stoichiometry: {X: -1}
"""

_T = 6.0
_SOURCE = "supplied.supply.source"


def _grown(rate):
    """``dX/dsource`` at ``_T`` for the net growth ``rate``: ``(e^(rate t) - 1) / rate``."""
    return (np.exp(rate * _T) - 1.0) / rate


@pytest.fixture(scope="module")
def supplied(tmp_path_factory):
    path = tmp_path_factory.mktemp("supplied") / "supplied.yaml"
    path.write_text(_LINEAR)
    return aquakin.load_model_from_file(path)


@pytest.fixture(scope="module")
def tank(supplied):
    """A tank with a residence time of 10 d, so its net growth rate is 0.4 /d."""
    plant = Plant("tank", time_unit="d")
    plant.add_unit(
        CSTRUnit("tank", supplied, volume=1000.0, input_port_names=["in"], conditions={"T": 293.15})
    )
    plant.add_influent("feed", supplied.influent({"X": 0.0}, Q=100.0), to="tank.in")
    return plant


def _tank_sensitivity(tank, source=0.0, wrt=(_SOURCE,), wrt_initial=None, **settings):
    _, _, S = tank.solve_sensitivity(
        tank.parameter_values({_SOURCE: source}), list(wrt), wrt_initial=wrt_initial, t_span=(0.0, _T),
        y0=0.0 * tank.initial_state(), settings=PlantSensitivitySettings(**settings))
    return np.asarray(S[-1, 0])


@pytest.mark.parametrize("sens_params", [["supply.source"], ["supply.source", "growth.mu"]],
                         ids=["alone", "with another"])
def test_a_reactor_controls_it(supplied, sens_params):
    """Alone it takes the dense corrector, with another parameter the shared one."""
    reactor = aquakin.BatchReactor(supplied, supplied.default_conditions(),
                                   settings=aquakin.SolverSettings(rtol=1e-6))
    _, S = reactor.solve_sensitivity(
        jnp.zeros(1), (0.0, _T), params=supplied.default_parameters(), sens_params=sens_params)
    assert S[-1, 0, 0] == pytest.approx(_grown(0.5), rel=1e-4)


@pytest.mark.parametrize("corrector", ["staggered", "simultaneous"])
def test_a_plant_controls_it(tank, corrector):
    assert _tank_sensitivity(tank, corrector=corrector) == pytest.approx(_grown(0.4), rel=1e-4)


@pytest.mark.parametrize("corrector", ["staggered", "simultaneous"])
def test_param_scale_controls_a_parameter_near_zero(tank, corrector):
    """A supply of 1e-12 keeps its own size by default, which controls nothing here;
    ``param_scale`` says what its size is."""
    given = _tank_sensitivity(tank, source=1e-12, corrector=corrector, param_scale=1.0)
    assert given == pytest.approx(_grown(0.4), rel=1e-4)
    default = _tank_sensitivity(tank, source=1e-12, corrector=corrector)
    assert abs(default[0] / _grown(0.4) - 1.0) > 0.01


def test_param_scale_goes_to_the_parameters_in_order(tank):
    """The supply's sensitivity is the one that moves, so its own scale is what
    controls it: given the other way round, the answer is off."""
    asked = {"wrt": (_SOURCE, "supplied.growth.mu"), "source": 1e-12}
    in_order = _tank_sensitivity(tank, param_scale=[1.0, 1e-12], **asked)
    assert in_order[0] == pytest.approx(_grown(0.4), rel=1e-4)
    swapped = _tank_sensitivity(tank, param_scale=[1e-12, 1.0], **asked)
    assert abs(swapped[0] / _grown(0.4) - 1.0) > 1e-3


def test_an_initial_state_keeps_its_own_scale(tank):
    """``param_scale`` is for the ``wrt`` parameters: a tiny one leaves the
    initial state's column as well controlled as before."""
    S = _tank_sensitivity(tank, wrt_initial=["tank.X"], param_scale=1e-12)
    assert S[1] == pytest.approx(np.exp(0.4 * _T), rel=1e-4)


@pytest.mark.parametrize("scale, message", [
    ([1.0, 1.0], "one value or one per wrt parameter"),
    (0.0, "positive and finite"),
    (-1.0, "positive and finite"),
    (float("nan"), "positive and finite"),
    ([float("inf")], "positive and finite"),
])
def test_a_scale_that_controls_nothing_is_refused(tank, scale, message):
    with pytest.raises(ValueError, match=message):
        _tank_sensitivity(tank, param_scale=scale)
