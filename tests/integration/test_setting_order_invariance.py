"""A reactor's answer does not depend on when a solver setting was set (#1611,
step 1).

A setting assigned after a first solve (``reactor.rtol = ...``) must give the
next solve exactly what a reactor built with that setting gives: a compiled
program that bakes a setting in has to be keyed on it, or the old one is reused
silently (#1638, #1639). The reactors are every exported class whose
constructor takes ``settings``, so a reactor added later fails
:func:`test_every_reactor_with_settings_is_checked` until it has a case, and
the routes are each reactor's ``solve``, its ``solve_sensitivity`` where it has
one, and the CFD reactor's ``step``.

Each case builds a reactor at a loose setting, runs the route once (compiling
it), sets the tight value and runs again, and requires the result to equal, bit
for bit, that of a reactor built at the tight value. That result must also
differ from the loose reactor's, so a route the setting does not reach is not
counted as a pass. ``rtol`` and ``atol`` are checked; the integrator settings
``solve_sensitivity`` reads only at construction are #1674.

Reactors of one model with the same settings share their compiled programs, so
an edit must not leak through them either: after one reactor's setting is
changed and run, a fresh reactor built with that setting must give what a
reactor of its own (on a copy of the model, so sharing nothing) gives. The
dispersed-flow limiter's scale, once fixed at construction, was carried this
way to every later reactor with those settings (#1707).
"""

import dataclasses
import inspect

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from tests.helpers import SECONDS_PER_DAY

#: The decay A -> B from A = 1 (the conftest ``simple_model``).
C0 = jnp.asarray([1.0, 0.0])
SPAN = (0.0, 10.0)
T_EVAL = jnp.linspace(0.0, 10.0, 6)
SENS = ["A_to_B.k"]
#: A loose and a tight value of each setting: far enough apart that every
#: route gives a different answer at each.
SETTINGS = {"rtol": (1e-2, 1e-10), "atol": (1e-2, 1e-12)}


def _conditions(model):
    return model.default_conditions()


BUILDERS = {
    "BatchReactor": lambda m, s: aquakin.BatchReactor(m, _conditions(m), settings=s),
    "PlugFlowReactor": lambda m, s: aquakin.PlugFlowReactor(
        m, _conditions(m), 6, 10.0, 1.0, settings=s
    ),
    "DispersedFlowReactor": lambda m, s: aquakin.DispersedFlowReactor(
        m,
        _conditions(m),
        aquakin.AxialGeometry(length=10.0, n_cells=8),
        velocity=1.0,
        dispersion_number=0.05,
        inlet={"A": 1.0},
        settings=s,
    ),
    "TanksInSeries": lambda m, s: aquakin.TanksInSeries(
        m, _conditions(m), 3, 10.0, inlet={"A": 1.0}, settings=s
    ),
    "BiofilmReactor": lambda m, s: aquakin.BiofilmReactor(
        m,
        _conditions(m),
        n_layers=4,
        thickness=1e-3,
        area_per_volume=100.0,
        diffusivity=1e-3 * SECONDS_PER_DAY,
        boundary_layer=1e-4,
        settings=s,
    ),
    "ParticleTrackReactor": lambda m, s: aquakin.ParticleTrackReactor(
        m,
        aquakin.Track(t=jnp.asarray([0.0, 5.0, 10.0]), fields={"T": jnp.full(3, 293.15)}),
        settings=s,
    ),
    "CFDReactor": lambda m, s: aquakin.CFDReactor(m, settings=s),
}


def _sens(sol_and_S):
    sol, S = sol_and_S
    return np.concatenate([np.ravel(sol.C), np.ravel(S)])


#: Each route of each reactor, and the array it returns.
ROUTES = {
    ("BatchReactor", "solve"): lambda r, p: r.solve(C0, SPAN, T_EVAL, params=p).C,
    ("BatchReactor", "solve_sensitivity"): lambda r, p: _sens(
        r.solve_sensitivity(C0, SPAN, T_EVAL, params=p, sens_params=SENS)
    ),
    ("PlugFlowReactor", "solve"): lambda r, p: r.solve(C0, params=p).C,
    ("PlugFlowReactor", "solve_sensitivity"): lambda r, p: _sens(
        r.solve_sensitivity(C0, params=p, sens_params=SENS)
    ),
    ("DispersedFlowReactor", "solve"): lambda r, p: r.solve(C0, SPAN, T_EVAL, params=p).C,
    ("DispersedFlowReactor", "solve_sensitivity"): lambda r, p: _sens(
        r.solve_sensitivity(C0, SPAN, T_EVAL, params=p, sens_params=SENS)
    ),
    ("TanksInSeries", "solve"): lambda r, p: r.solve(C0, SPAN, T_EVAL, params=p).C,
    ("TanksInSeries", "solve_sensitivity"): lambda r, p: _sens(
        r.solve_sensitivity(C0, SPAN, T_EVAL, params=p, sens_params=SENS)
    ),
    ("BiofilmReactor", "solve"): lambda r, p: r.solve(C0, SPAN, T_EVAL, params=p).C,
    ("BiofilmReactor", "solve_sensitivity"): lambda r, p: _sens(
        r.solve_sensitivity(C0, SPAN, T_EVAL, params=p, sens_params=SENS)
    ),
    ("ParticleTrackReactor", "solve"): lambda r, p: r.solve(C0, params=p).C,
    ("CFDReactor", "step"): lambda r, p: r.step(
        np.tile([1.0, 0.0], (3, 1)), {"T": np.full(3, 293.15)}, 10.0, params=p
    ),
}

_ROUTE_NAMES = ("solve", "solve_sensitivity", "step")

#: Routes that fail on a known open bug, left out until its fix lands and put
#: back by the change that merges the fix (never skipped or xfailed).
AWAITING_FIX: dict[tuple[str, str], str] = {}


def _reactors_with_settings() -> set[str]:
    return {
        name
        for name in aquakin.__all__
        if inspect.isclass(cls := getattr(aquakin, name))
        and "settings" in inspect.signature(cls.__init__).parameters
    }


def test_every_reactor_with_settings_is_checked():
    """Each exported class built with ``settings`` has a builder, and each of
    its routes (``solve``, ``solve_sensitivity``, ``step``) a case."""
    reactors = _reactors_with_settings()
    assert reactors == set(BUILDERS)
    declared = {
        (name, route)
        for name in reactors
        for route in _ROUTE_NAMES
        if callable(getattr(getattr(aquakin, name), route, None))
    }
    assert declared == set(ROUTES)


@dataclasses.dataclass(frozen=True)
class _EditedRuns:
    """What one route returned in each run of :func:`edited_runs`, in run order."""

    alone: np.ndarray  #: a reactor built tight on its own copy of the model
    before: np.ndarray  #: a reactor built loose
    after: np.ndarray  #: that reactor, set tight
    fresh: np.ndarray  #: a reactor built tight on the model the edited one used


@pytest.fixture(
    scope="module",
    params=[
        pytest.param((route, setting), id="-".join((*route, setting)))
        for route in sorted(set(ROUTES) - set(AWAITING_FIX))
        for setting in sorted(SETTINGS)
    ],
)
def edited_runs(request, simple_model):
    """One route run by four reactors around one edit of a setting.

    Both tests below read the same four runs. Each needs the loose run, the
    edited one and the fresh one, and every run of a route whose programs a
    reactor keeps to itself (a sensitivity solve, the CFD step) is a compile of
    its own. The arrays are read-only.
    """
    (name, method), setting = request.param
    loose, tight = SETTINGS[setting]
    params = simple_model.default_parameters()

    def build(model, value):
        return BUILDERS[name](model, aquakin.SolverSettings(**{setting: value}))

    def run(reactor):
        result = np.array(ROUTES[name, method](reactor, params))
        result.setflags(write=False)
        return result

    alone = run(build(dataclasses.replace(simple_model), tight))
    edited = build(simple_model, loose)
    before = run(edited)
    setattr(edited, setting, tight)
    after = run(edited)
    return _EditedRuns(alone, before, after, fresh=run(build(simple_model, tight)))


def test_a_setting_changed_after_a_solve_reaches_the_next(edited_runs):
    """Set after a first run, the setting gives the next run exactly what a
    reactor built with it gives, which differs from the loose reactor's."""
    runs = edited_runs
    assert not np.array_equal(runs.before, runs.fresh), "the setting does not change this route"
    np.testing.assert_array_equal(runs.after, runs.fresh)


def test_an_edited_reactor_s_programs_do_not_reach_a_fresh_one(edited_runs):
    """A reactor built at the tight setting after another was loosened, run,
    tightened and run again gives, bit for bit, what a reactor sharing no
    program with them gives."""
    np.testing.assert_array_equal(edited_runs.fresh, edited_runs.alone)


def test_rtol_set_after_a_solve_reaches_the_next_at_a_given_atol(simple_model):
    """``rtol`` is part of the compiled program's key in its own right. A default
    ``atol`` is made from ``rtol``, so in the cases above a new ``rtol`` also
    brings a new ``atol``, which would hide a key without it; an ``atol`` that
    was given does not move. Every reactor's key is made by one function."""
    loose, tight = SETTINGS["rtol"]
    params = simple_model.default_parameters()

    def reactor(rtol):
        settings = aquakin.SolverSettings(rtol=rtol, atol=1e-12)
        return BUILDERS["BatchReactor"](dataclasses.replace(simple_model), settings)

    def solve(r):
        return np.asarray(ROUTES["BatchReactor", "solve"](r, params))

    edited = reactor(loose)
    before = solve(edited)
    edited.rtol = tight
    after = solve(edited)
    assert not np.array_equal(before, after)
    np.testing.assert_array_equal(after, solve(reactor(tight)))
