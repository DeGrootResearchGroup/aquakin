"""``copy.deepcopy`` of a reactor gives an independent one that solves the same (#2281)."""

import copy

import diffrax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.integrate.reactor_parameters import ReactorParameters, parameter_model
from tests.conftest import FIXTURES

C0, SPAN = jnp.array([0.5, 0.0]), (0.0, 8.0)
#: An explicit solver compiles in a quarter of the time of the default one.
SETTINGS = aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(solver=diffrax.Tsit5()))


@pytest.fixture(scope="module")
def decay():
    """First-order decay of A at ``0.1 f`` per unit time."""
    return aquakin.load_model_from_file(FIXTURES / "dose_decay.yaml")


def _dispersed(model, dose=1.0):
    return aquakin.DispersedFlowReactor(
        model, aquakin.SpatialConditions.uniform(f=dose), aquakin.AxialGeometry(5.0, 10), 0.5, dispersion=0.2,
        inlet={"A": 1.0}, settings=SETTINGS)


def _tanks(model, dose=1.0):
    return aquakin.TanksInSeries(
        model, aquakin.SpatialConditions.uniform(f=dose), 3, 10.0, inlet={"A": 1.0}, settings=SETTINGS)


def _batch(model, dose=1.0):
    return aquakin.BatchReactor(model, aquakin.SpatialConditions.uniform(f=dose), settings=SETTINGS)


def _solved(reactor):
    return np.asarray(reactor.solve(C0, SPAN).C)


@pytest.mark.parametrize("build", [_dispersed, _tanks, _batch])
@pytest.mark.parametrize("solved_first", [False, True])
def test_a_deep_copy_solves_the_same_and_is_independent(decay, build, solved_first):
    """Its conditions edited in place, and its tolerance, leave the original's answer."""
    original = build(decay)
    right = _solved(build(decay))
    if solved_first:
        _solved(original)
    copied = copy.deepcopy(original)
    np.testing.assert_array_equal(_solved(copied), right)
    copied.conditions.fields["f"] = jnp.array([4.0])
    copied.rtol = 1e-4
    np.testing.assert_array_equal(_solved(original), right)
    edited = build(decay, 4.0)
    edited.rtol = 1e-4
    np.testing.assert_array_equal(_solved(copied), _solved(edited))
    assert np.max(np.abs(_solved(copied) - right)) > 1e-2


def test_a_deep_copied_dispersed_flow_reactor_names_its_own_parameters(decay):
    """Its dispersion number too, on the one model it solves with."""
    original = _dispersed(decay)
    copied = copy.deepcopy(original)
    view = parameter_model(copied)
    assert view.model is copied.model
    assert view.parameters == parameter_model(original).parameters == ["A_to_B.k", "dispersion_number"]
    assert view.time_unit == decay.time_unit  # one of the model's, through the view
    params = jnp.array([0.2, 0.3])
    got, right = (np.asarray(r.solve(C0, SPAN, params=params).C) for r in (copied, original))
    np.testing.assert_array_equal(got, right)
    assert np.max(np.abs(got - _solved(original))) > 1e-3


def test_a_copy_of_a_parameter_view_answers_as_the_view(decay):
    view = parameter_model(_dispersed(decay))
    for copied in (copy.copy(view), copy.deepcopy(view)):
        assert type(copied) is ReactorParameters
        np.testing.assert_array_equal(copied.default_parameters(), view.default_parameters())
        assert copied.species == view.species


def test_a_name_neither_the_view_nor_its_model_has_is_an_attribute_error(decay):
    view = parameter_model(_dispersed(decay))
    with pytest.raises(AttributeError, match="no attribute 'nothing'"):
        _ = view.nothing
    with pytest.raises(AttributeError, match="this ReactorParameters has no model set"):
        _ = object.__new__(ReactorParameters).species_units
