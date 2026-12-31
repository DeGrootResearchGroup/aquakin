"""An edit of a reactor's public settings must not reach another reactor (#2052).

Reactors of one model and equal settings share compiled programs, so a program is
keyed on what it was compiled from. A geometry or a condition grid that no longer
matches the reactor's attributes would otherwise be stored under the edited
values, and served to a reactor built correctly with them.
"""

import copy
import gc
import weakref

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.integrate import _cache
from aquakin.integrate.trace_release import release_traces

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


def _sensitivity(reactor, *args):
    names = [reactor.model.parameters[0]]
    _, S = reactor.solve_sensitivity(
        jnp.array([1.0, 0.0]), *args, params=reactor.model.default_parameters(), sens_params=names)
    return np.asarray(S)


@pytest.mark.parametrize(
    "name, value", [("length", 8.0), ("velocity", 0.25), ("conditions", PROFILE), ("conditions", UNIFORM)])
def test_an_edit_of_a_plug_flow_reactor_is_used(decay, name, value):
    """After a solve and a sensitivity solve at the old value."""
    built = {"conditions": LAMP, "length": 5.0, "velocity": 0.5}

    def reactor(**given):
        given = built | given
        return aquakin.PlugFlowReactor(
            decay, given["conditions"], 3, given["length"], given["velocity"], settings=SETTINGS)

    edited = reactor()
    before = _outlet(edited), _sensitivity(edited)
    setattr(edited, name, value)
    new = reactor(**{name: value})
    assert _outlet(edited) == _outlet(new) != before[0]
    np.testing.assert_array_equal(_sensitivity(edited), _sensitivity(new))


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


def _dispersed(model, conditions=UNIFORM):
    return aquakin.DispersedFlowReactor(
        model, conditions, aquakin.AxialGeometry(5.0, 20), 0.5, dispersion=0.2, inlet={"A": 1.0},
        settings=SETTINGS)


def _tanks(model, conditions=UNIFORM):
    return aquakin.TanksInSeries(model, conditions, 4, 10.0, inlet={"A": 1.0}, settings=SETTINGS)


def _biofilm(model, **given):
    return aquakin.BiofilmReactor(
        model, UNIFORM, **{"n_layers": 3, "thickness": 1e-3, "area_per_volume": 100.0,
                           "diffusivity": 2e-2, "boundary_layer": 1e-4, "feed": jnp.array([1.0, 0.0]),
                           "dilution_rate": 1.0, **given}, settings=SETTINGS)


@pytest.mark.parametrize(
    "build, name, value",
    [(_dispersed, name, value) for name, value in (
        ("length", 8.0), ("velocity", 1.0), ("geometry", aquakin.AxialGeometry(8.0, 20)), ("grid", None))]
    + [(_tanks, "grid", None)]
    + [(_biofilm, name, value) for name, value in (
        ("n_layers", 4), ("thickness", 2e-3), ("boundary_layer", 2e-4), ("soluble_mask", None))],
)
def test_an_edit_the_grid_would_not_follow_is_refused(decay, build, name, value):
    reactor = build(decay)
    old = getattr(reactor, name)
    with pytest.raises(AttributeError, match=rf"{type(reactor).__name__}\.{name} is fixed when the "
                       rf"reactor is built.*Build a new reactor with the {name} you want"):
        setattr(reactor, name, value)
    assert getattr(reactor, name) is old


@pytest.mark.parametrize("build, n", [(_dispersed, 20), (_tanks, 4)])
def test_conditions_assigned_are_checked_as_those_given_to_the_constructor(decay, build, n):
    """One location or one per cell, and both are used."""
    three = aquakin.SpatialConditions(fields={"f": jnp.asarray([1.0, 4.0, 4.0])})
    each = aquakin.SpatialConditions(fields={"f": jnp.linspace(1.0, 4.0, n)})
    message = rf"conditions must have 1 location or one per cell \({n}\), got 3"
    with pytest.raises(ValueError, match=message):
        build(decay, three)
    edited = build(decay)

    def outlet(r):
        return float(r.steady_state().C[0, 0])

    before = outlet(edited)
    with pytest.raises(ValueError, match=message):
        edited.conditions = three
    assert outlet(edited) == before
    edited.conditions = each
    assert outlet(edited) == outlet(build(decay, each)) < before


def test_an_edited_residence_time_is_used(decay):
    def outlets(r):
        span = (0.0, 15.0)
        return float(r.solve(jnp.zeros(2), span).C[-1, 0]), _sensitivity(r, span)

    edited, new = _tanks(decay), aquakin.TanksInSeries(
        decay, UNIFORM, 4, 20.0, inlet={"A": 1.0}, settings=SETTINGS)
    before = outlets(edited)
    edited.residence_time = 20.0
    after, right = outlets(edited), outlets(new)
    assert after[0] == right[0] != before[0]
    np.testing.assert_array_equal(after[1], right[1])


@pytest.mark.parametrize(
    "name, value",
    [("area_per_volume", 1000.0), ("dilution_rate", 0.5), ("clamp_bulk", True), ("packing_fraction", 0.1)])
def test_an_edit_of_a_biofilm_reactor_after_a_solve_is_used(decay, name, value):
    """``packing_fraction`` caps the solids a layer forms, here the product."""
    given = {"max_density": 5.0} if name == "packing_fraction" else {}

    def answers(r):
        span = (0.0, 5.0)
        return float(r.solve(jnp.array([1.0, 0.0]), span).C[-1, 1]), _sensitivity(r, span)

    edited = _biofilm(decay, **given)
    before = answers(edited)
    setattr(edited, name, value)
    after, right = answers(edited), answers(_biofilm(decay, **{**given, name: value}))
    assert after[0] == right[0] != before[0]
    np.testing.assert_array_equal(after[1], right[1])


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


@pytest.mark.parametrize("solved_first", [False, True])
@pytest.mark.parametrize("mask", [[True, False], [False, True], [False, False]])
def test_an_assigned_fixed_mask_is_used(decay, mask, solved_first):
    """Before and after a solve and a sensitivity solve: the answer is that of a
    reactor built with the mask, and holding a species fixed changes it."""

    def answers(r):
        span = (0.0, 5.0)
        return np.asarray(r.solve(jnp.array([1.0, 0.1]), span).profile), _sensitivity(r, span)

    built_with = [True, True]
    edited = _biofilm(decay, fixed_mask=jnp.array(built_with))
    before = answers(_biofilm(decay, fixed_mask=jnp.array(built_with)))
    if solved_first:
        np.testing.assert_array_equal(answers(edited)[0], before[0])
    edited.fixed_mask = mask
    after, right = answers(edited), answers(_biofilm(decay, fixed_mask=jnp.array(mask)))
    np.testing.assert_array_equal(after[0], right[0])
    np.testing.assert_array_equal(after[1], right[1])
    assert np.max(np.abs(after[0] - before[0])) > 1e-3
    held = np.array(mask)
    np.testing.assert_array_equal(after[0][..., held], np.broadcast_to([1.0, 0.1], after[0].shape)[..., held])


def test_a_fixed_mask_of_the_wrong_shape_is_refused_when_assigned(decay):
    reactor = _biofilm(decay)
    old = reactor.fixed_mask
    with pytest.raises(ValueError, match=r"fixed_mask must have shape \(2,\); got \(3,\)"):
        reactor.fixed_mask = [True, False, False]
    assert reactor.fixed_mask is old


def test_a_copy_and_its_original_each_use_their_own_mask(decay):
    """``copy.copy`` shares the compiled solves, so a mask assigned on the copy must
    not be taken for one assigned on the original."""

    def answers(r):
        span = (0.0, 5.0)
        return np.asarray(r.solve(jnp.array([1.0, 0.1]), span).profile), _sensitivity(r, span)

    original = _biofilm(decay, fixed_mask=jnp.array([True, True]))
    answers(original)
    copied = copy.copy(original)
    masks = {"copy": [False, True], "original": [False, False]}
    copied.fixed_mask = masks["copy"]
    of_copy = answers(copied)
    original.fixed_mask = masks["original"]
    for got, mask in ((of_copy, masks["copy"]), (answers(original), masks["original"]), (answers(copied), masks["copy"])):
        right = answers(_biofilm(decay, fixed_mask=jnp.array(mask)))
        np.testing.assert_array_equal(got[0], right[0])
        np.testing.assert_array_equal(got[1], right[1])


# --- A kept program that JAX traces again (#2170) ---------------------------------
#
# It must still be the program of the settings in its key, whatever has been assigned
# since to the reactor that built it.


def _explicit(reactor):
    """``reactor`` on an explicit solver, which compiles in a quarter of the time."""
    reactor.solver = diffrax.Tsit5()
    return reactor


def _film(model):
    """A film slow enough to diffuse for an explicit solver, that every setting acts on."""
    return _explicit(_biofilm(
        model, n_layers=2, diffusivity=2e-6, max_density=5.0, fixed_mask=jnp.array([False, False])))


SPAN, START = (0.0, 5.0), jnp.array([1.0, 0.1])


def _profile(reactor):
    return np.asarray(reactor.solve(START, SPAN).profile)


def _sweep(reactor):
    """The solve mapped over the rate constant: like a gradient, it takes the kept
    program into a trace of its own, and compiles far faster."""
    rates = reactor.model.default_parameters() * jnp.array([[1.0], [2.0]])
    return np.asarray(jax.vmap(lambda p: reactor.solve(START, SPAN, params=p).profile[-1])(rates))


def _span_sensitivity(reactor):
    return _sensitivity(reactor, SPAN)


def _steady_profile(reactor):
    return np.asarray(reactor.steady_state().profile)


def _check_kept_program(original, others, name, value, answer, clear):
    """``others`` answer as ``original`` did before ``name`` was assigned on it."""
    right = answer(original)
    others = [other(original) for other in others]
    setattr(original, name, value)
    for other in others:
        clear()
        np.testing.assert_array_equal(answer(other), right)
    assert np.max(np.abs(answer(original) - right)) > 1e-6  # the setting matters


@pytest.mark.parametrize(
    "name, value",
    [("area_per_volume", 5000.0), ("dilution_rate", 9.0), ("clamp_bulk", True), ("packing_fraction", 0.1),
     ("fixed_mask", [True, False])])
def test_a_copied_biofilm_reactor_keeps_its_settings(decay, name, value):
    _check_kept_program(
        _film(decay), [copy.copy, copy.deepcopy], name, value, _profile, jax.clear_caches)


@pytest.mark.parametrize("answer, clear", [(_span_sensitivity, jax.clear_caches), (_sweep, release_traces)])
def test_a_sensitivity_and_a_sweep_of_a_copied_biofilm_reactor_keep_its_settings(decay, answer, clear):
    """The sweep traces the kept solve again once aquakin itself has released its
    traces, as it does every so many programs: no caller has to clear anything."""
    _check_kept_program(
        _film(decay), [copy.copy, copy.deepcopy], "area_per_volume", 5000.0, answer, clear)


def _lit_tanks(model):
    return _tanks(model, aquakin.SpatialConditions(fields={"f": jnp.asarray([1.0, 4.0, 4.0, 4.0])}))


@pytest.mark.parametrize(
    "build, name, value, answer",
    [(_tanks, "residence_time", 30.0, answer) for answer in (_profile, _span_sensitivity, _steady_profile)]
    + [(_lit_tanks, "conditions", UNIFORM, _steady_profile), (_dispersed, "atol", 0.1, _steady_profile)])
def test_an_edited_axial_reactor_does_not_reach_a_copy_or_an_equal_one(decay, build, name, value, answer):
    """Reactors of equal settings share programs, so no copy is needed here. The
    ``atol`` of a dispersed-flow reactor sets its limiter's scale."""

    def equal(_):
        return _explicit(build(decay))

    _check_kept_program(equal(None), [copy.copy, equal], name, value, answer, jax.clear_caches)


def test_a_kept_program_does_not_keep_its_reactor(decay):
    """The shared cache outlives the reactors, and one holds its own compiled solves."""
    reactor = _tanks(decay)
    reactor.steady_state()
    held = weakref.ref(reactor)
    del reactor
    gc.collect()
    assert held() is None and _cache._SOLVER_CACHE


@pytest.mark.parametrize("build, n", [(_tanks, 4), (_dispersed, 20)])
def test_conditions_edited_in_place_do_not_reach_an_equal_reactor(decay, build, n):
    """The conditions are a mutable object, and a program is compiled for their number
    of locations."""

    def lit():
        return _explicit(build(decay, aquakin.SpatialConditions(fields={"f": jnp.linspace(1.0, 8.0, n)})))

    edited, equal = lit(), lit()
    right = _sweep(edited)
    edited.conditions.fields["f"] = jnp.array([1.0])
    release_traces()
    np.testing.assert_array_equal(_sweep(equal), right)
    assert np.max(np.abs(_sweep(edited) - right)) > 1e-3


class _FastTanks(aquakin.TanksInSeries):
    """A caller's train that changes faster by a factor it keeps in a dict of its own,
    leaves it out of its copies, and lets nothing be assigned twice."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.gain_cache = {"gain": 2.0}
        self.built = True

    def __setattr__(self, name, value):
        if "built" in self.__dict__ and name in self.__dict__:
            raise AttributeError(f"{name} is set once")
        super().__setattr__(name, value)

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k != "gain_cache"}

    def _make_rhs(self, *args, **kwargs):
        rhs, gain = super()._make_rhs(*args, **kwargs), self.gain_cache["gain"]
        return lambda t, cells, given: gain * rhs(t, cells, given)


def test_a_subclass_solves_with_what_it_keeps_itself(decay):
    """Twice as fast is the plain train over twice the time."""
    settings = aquakin.SolverSettings(rtol=1e-8, integrator=aquakin.IntegratorConfig(solver=diffrax.Tsit5()))
    fast = _FastTanks(decay, UNIFORM, 4, 10.0, inlet={"A": 1.0}, settings=settings)
    plain = _explicit(_tanks(decay))
    twice = np.asarray(plain.solve(START, (0.0, 10.0)).profile)
    _cache._SOLVER_CACHE.clear()  # a subclass shares its parent's key
    np.testing.assert_allclose(_profile(fast), twice, rtol=1e-6)
