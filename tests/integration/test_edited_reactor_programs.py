"""An edit of a reactor's public settings must not reach another reactor (#2052).

Reactors of one model and equal settings share compiled programs, so a program is
keyed on what it was compiled from. A geometry or a condition grid that no longer
matches the reactor's attributes would otherwise be stored under the edited
values, and served to a reactor built correctly with them.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.integrate import _cache

SETTINGS = aquakin.SolverSettings(rtol=1e-8)
#: A lamp of triangular profile over 5 nodes, and one of 5 unequal nodes.
LAMP = aquakin.SpatialConditions(fields={"f": jnp.asarray([0.0, 4.0, 0.0, 0.0, 0.0])})
PROFILE = aquakin.SpatialConditions(fields={"f": jnp.asarray([1.0, 4.0, 4.0, 4.0, 1.0])})
UNIFORM = aquakin.SpatialConditions.uniform(f=1.0)


@pytest.fixture(autouse=True)
def empty_cache(monkeypatch):
    """No program of another test: the first solve here compiles its own."""
    monkeypatch.setattr(_cache, "_SOLVER_CACHE", {})


@pytest.fixture(scope="module")
def decay():
    """First-order decay of A at ``0.1 f`` per unit time."""
    return aquakin.load_model_from_file("tests/fixtures/dose_decay.yaml")


def _pfr(model, conditions, length=5.0):
    return aquakin.PlugFlowReactor(model, conditions, 3, length, 0.5, settings=SETTINGS)


def _outlet(reactor):
    return float(reactor.solve(jnp.array([1.0, 0.0])).C[-1, 0])


def _decayed(conditions, length=5.0):
    """The plug-flow outlet in closed form: ``exp(-k ∫f dx / u)``."""
    f = np.asarray(conditions.fields["f"])
    return np.exp(-0.1 / 0.5 * np.trapezoid(f, np.linspace(0.0, length, f.size)))


def test_an_edited_length_does_not_reach_a_new_plug_flow_reactor(decay):
    edited = _pfr(decay, LAMP)
    _outlet(edited)
    edited.length = 8.0
    _outlet(edited)
    assert _outlet(_pfr(decay, LAMP, 8.0)) == pytest.approx(_decayed(LAMP, 8.0), rel=1e-6)


def test_assigned_uniform_conditions_do_not_reach_a_new_plug_flow_reactor(decay):
    """The program of an edited reactor takes its conditions as uniform; a new
    reactor built with a profile must not be given it."""
    edited = _pfr(decay, PROFILE)
    edited.conditions = UNIFORM
    assert _outlet(edited) == pytest.approx(np.exp(-1.0), rel=1e-6)
    assert _outlet(_pfr(decay, PROFILE)) == pytest.approx(_decayed(PROFILE), rel=1e-6)


@pytest.mark.parametrize("solve", ["steady_state", "solve"])
def test_an_edited_length_does_not_reach_a_new_dispersed_flow_reactor(decay, solve, monkeypatch):
    def reactor(length):
        return aquakin.DispersedFlowReactor(
            decay, UNIFORM, aquakin.AxialGeometry(length, 20), 0.5, dispersion=0.2,
            inlet={"A": 1.0}, settings=SETTINGS)

    def outlet(r):
        if solve == "steady_state":
            return float(r.steady_state().C[0, 0])
        return float(r.solve(jnp.zeros(2), (0.0, 15.0)).C[-1, 0])

    right = outlet(reactor(8.0))
    monkeypatch.setattr(_cache, "_SOLVER_CACHE", {})
    edited = reactor(5.0)
    assert abs(outlet(edited) / right - 1.0) > 0.1
    edited.length = 8.0
    outlet(edited)
    assert outlet(reactor(8.0)) == right


def test_a_dilution_rate_assigned_before_the_first_solve_is_used(simple_model):
    """The bulk of a biofilm reactor with no film exchange to speak of is a stirred
    tank, so its dilution rate sets the steady concentration."""
    model = simple_model

    def reactor(rate):
        return aquakin.BiofilmReactor(
            model, model.default_conditions(), n_layers=3, thickness=1e-3, area_per_volume=100.0,
            diffusivity=2e-2, boundary_layer=1e-4, feed=jnp.array([1.0, 0.0]), dilution_rate=rate,
            settings=SETTINGS)

    def bulk(r):
        return float(r.solve(jnp.array([0.5, 0.0]), (0.0, 30.0)).C[-1, 0])

    right = bulk(reactor(5.0e4))
    for built_with in (1.0e3, 0.0):
        edited = reactor(built_with)
        edited.dilution_rate = 5.0e4
        assert bulk(edited) == right
    assert abs(bulk(reactor(1.0e3)) - right) > 0.01
