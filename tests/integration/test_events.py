"""Located event / discontinuity handling on the reactor and plant solves.

The driver is exercised on the first-order-decay fixture (``A -> B`` with rate
``k*[A]``, analytic ``A(t) = A0 e^{-kt}``), so every reset has a closed-form
expectation. The plant tests use the one-tank plant, whose state also has a
closed form.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import BatchReactor, Event, SpatialConditions, solve_with_events


@pytest.fixture(scope="module")
def reactor(simple_model):
    return BatchReactor(simple_model, SpatialConditions.uniform(T=293.15))


def _A0(net):
    return net.concentrations({"A": 1.0})


# --- the generic driver (no reactor) -----------------------------------------

def _const_rhs(rate):
    return lambda t, y, args: rate * jnp.ones_like(y)


def test_time_event_resets_at_known_time():
    teval = jnp.array([0.0, 0.25, 0.5, 0.75, 1.0])
    ev = Event(at_times=[0.5], apply=lambda t, y, a: y + 10.0, name="bump")
    res = solve_with_events(_const_rhs(1.0), jnp.array([0.0]), 1.0,
                            t0=0.0, t1=1.0, t_eval=teval, events=[ev],
                            rtol=1e-9, atol=1e-11)
    # dy/dt = 1: pre-reset 0.5 at the boundary, then +10 -> 10.75, 11.0.
    np.testing.assert_allclose(np.asarray(res.ys[:, 0]),
                               [0.0, 0.25, 0.5, 10.75, 11.0], atol=1e-6)
    assert res.log == [(0.5, "bump")]


def test_state_event_locates_crossing():
    teval = jnp.array([0.0, 0.25, 0.5, 0.75, 1.0])
    ev = Event(cond_fn=lambda t, y, a: y[0] - 0.5, direction=1,
               apply=lambda t, y, a: y + 10.0, name="cross")
    res = solve_with_events(_const_rhs(1.0), jnp.array([0.0]), 1.0,
                            t0=0.0, t1=1.0, t_eval=teval, events=[ev],
                            rtol=1e-9, atol=1e-11)
    # Same boundary convention as the time event: pre-reset 0.5 at t=0.5.
    np.testing.assert_allclose(np.asarray(res.ys[:, 0]),
                               [0.0, 0.25, 0.5, 10.75, 11.0], atol=1e-5)
    assert len(res.log) == 1 and res.log[0][1] == "cross"
    assert res.log[0][0] == pytest.approx(0.5, abs=1e-5)


@pytest.mark.parametrize("order", [("A", "B"), ("B", "A")])
@pytest.mark.parametrize("gap", [5e-4, 0.0])
@pytest.mark.parametrize(("rate", "direction"), [(1.0, 1), (-1.0, -1), (1.0, 0)])
def test_two_state_events_crossing_in_one_step_fire_in_time_order(order, gap, rate, direction):
    """``y' = (r, r)`` from ``y = 1 - r``: A crosses 1 at t = 1 and B crosses
    ``1 + r gap`` at ``1 + gap``, inside one step, upward or downward. The
    earliest root fires first, whichever is listed first, and the other at its
    own root; with no gap both fire at once. Each reset moves its own state
    back by 0.9, so both end at ``1 - r + 1.5 r - 0.9 r = 1 - 0.4 r``. The later-listed
    event's crossing used to be lost when it came first (#1651)."""
    threshold = {"A": 1.0, "B": 1.0 + rate * gap}
    index = {"A": 0, "B": 1}

    def event(name):
        i = index[name]
        return Event(cond_fn=lambda t, y, _, i=i, c=threshold[name]: y[i] - c,
                     direction=direction, apply=lambda t, y, _, i=i: y.at[i].add(-0.9 * rate),
                     name=name)

    res = solve_with_events(_const_rhs(rate), jnp.full(2, 1.0 - rate), None, t0=0.0, t1=1.5,
                            t_eval=jnp.asarray([1.5]), events=[event(n) for n in order],
                            rtol=1e-8, atol=1e-10)
    times = {name: t for t, name in res.log}
    assert len(res.log) == 2 and set(times) == {"A", "B"}
    assert res.log[0][1] == ("A" if gap else order[0])
    assert times["A"] == pytest.approx(1.0, abs=1e-9)
    assert times["B"] == pytest.approx(1.0 + gap, abs=1e-9)
    np.testing.assert_allclose(np.asarray(res.ys[-1]), 1.0 - 0.4 * rate, rtol=1e-9)


def test_two_state_roots_within_the_tolerance_fire_together():
    """B's root 1e-10 before A's, below the boundary tolerance (1.5e-9 here):
    the segment the listed-first A stops is not cut short to fire B alone;
    both fire at A's root, in that order, and both resets apply."""
    events = [
        Event(cond_fn=lambda t, y, _: y[0] - 1.0, direction=1,
              apply=lambda t, y, _: y.at[0].add(-0.9), name="A"),
        Event(cond_fn=lambda t, y, _: y[1] - (1.0 - 1e-10), direction=1,
              apply=lambda t, y, _: y.at[1].add(-0.9), name="B"),
    ]
    res = solve_with_events(_const_rhs(1.0), jnp.zeros(2), None, t0=0.0, t1=1.5,
                            t_eval=jnp.asarray([1.5]), events=events, rtol=1e-8, atol=1e-10)
    assert [name for _, name in res.log] == ["A", "B"]
    assert res.log[0][0] == res.log[1][0] == pytest.approx(1.0, abs=1e-9)
    np.testing.assert_allclose(np.asarray(res.ys[-1]), [0.6, 0.6], rtol=1e-9)


def test_a_boolean_state_event_that_holds_first_fires_first():
    """A boolean condition (B: ``y[1] > 0.9``) fires at the end of the step it
    first holds in. Listed after A (``y[0]`` crossing 1, at t = 1), it holds
    from t = 0.9 inside the same step, so it fires before A rather than after."""
    events = [
        Event(cond_fn=lambda t, y, _: y[0] - 1.0, direction=1,
              apply=lambda t, y, _: y.at[0].add(-0.9), name="A"),
        Event(cond_fn=lambda t, y, _: y[1] > 0.9, direction=1,
              apply=lambda t, y, _: y.at[1].add(-0.9), name="B", terminal=True),
    ]
    res = solve_with_events(_const_rhs(1.0), jnp.zeros(2), None, t0=0.0, t1=1.5,
                            t_eval=None, events=events, rtol=1e-8, atol=1e-10)
    assert [name for _, name in res.log] == ["B"]
    assert 0.9 < res.log[0][0] < 1.0


def test_state_event_just_after_a_time_event_does_not_repeat_it():
    """A state event located within the boundary tolerance after a time event
    (its threshold sits 1e-10 above where the reset lands, for dy/dt = 1)
    applies its own reset, and the time event's reset is not applied again:
    y(1) = 0.5 + 10 + 100 + 0.5."""
    state = Event(cond_fn=lambda t, y, a: y[0] - (10.5 + 1e-10), direction=1,
                  apply=lambda t, y, a: y + 100.0, name="cross")
    bump = Event(at_times=[0.5], apply=lambda t, y, a: y + 10.0, name="bump")
    res = solve_with_events(_const_rhs(1.0), jnp.array([0.0]), 1.0,
                            t0=0.0, t1=1.0, t_eval=jnp.array([1.0]),
                            events=[state, bump], rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(np.asarray(res.ys[:, 0]), [111.0], atol=1e-6)
    assert [name for _, name in res.log] == ["bump", "cross"]


def test_terminal_event_stops_and_pads():
    teval = jnp.array([0.0, 0.25, 0.5, 0.75, 1.0])
    ev = Event(cond_fn=lambda t, y, a: y[0] - 0.5, direction=1, terminal=True)
    res = solve_with_events(_const_rhs(1.0), jnp.array([0.0]), 1.0,
                            t0=0.0, t1=1.0, t_eval=teval, events=[ev],
                            rtol=1e-9, atol=1e-11)
    # Stops at t=0.5; later points hold the terminal state.
    np.testing.assert_allclose(np.asarray(res.ys[:, 0]),
                               [0.0, 0.25, 0.5, 0.5, 0.5], atol=1e-5)


def test_direction_filters_crossing():
    # y goes 0 -> up; a downward-only condition never fires.
    ev = Event(cond_fn=lambda t, y, a: y[0] - 0.5, direction=-1,
               apply=lambda t, y, a: y + 10.0)
    res = solve_with_events(_const_rhs(1.0), jnp.array([0.0]), 1.0,
                            t0=0.0, t1=1.0, t_eval=jnp.array([1.0]), events=[ev],
                            rtol=1e-9, atol=1e-11)
    assert res.log == []
    assert float(res.ys[-1, 0]) == pytest.approx(1.0, abs=1e-5)


def test_multiple_time_events_in_order():
    teval = jnp.linspace(0.0, 1.0, 11)
    evs = [Event(at_times=[0.3], apply=lambda t, y, a: y + 1.0, name="a"),
           Event(at_times=[0.7], apply=lambda t, y, a: y * 2.0, name="b")]
    res = solve_with_events(_const_rhs(0.0), jnp.array([1.0]), 0.0,
                            t0=0.0, t1=1.0, t_eval=teval, events=evs,
                            rtol=1e-9, atol=1e-11)
    # dy/dt=0 from y0=1: +1 at 0.3 -> 2, *2 at 0.7 -> 4.
    assert float(res.ys[-1, 0]) == pytest.approx(4.0, abs=1e-6)
    assert [n for _, n in res.log] == ["a", "b"]


def test_runaway_state_event_raises():
    # Each reset puts the state back a millionth below the threshold it rises
    # through, so it crosses again and again without getting anywhere.
    ev = Event(cond_fn=lambda t, y, a: y[0] - 0.5, apply=lambda t, y, a: y - 1e-6)
    with pytest.raises(RuntimeError, match="max_segments"):
        solve_with_events(_const_rhs(1.0), jnp.array([0.0]), 1.0,
                          t0=0.0, t1=1.0, t_eval=None, events=[ev],
                          rtol=1e-9, atol=1e-11, max_segments=5)


def test_event_validation():
    with pytest.raises(ValueError, match="exactly one trigger"):
        Event()
    with pytest.raises(ValueError, match="exactly one trigger"):
        Event(cond_fn=lambda *a: 0.0, at_times=[1.0])
    with pytest.raises(ValueError, match="direction"):
        Event(cond_fn=lambda *a: 0.0, direction=2)
    with pytest.raises(ValueError, match="increasing"):
        Event(at_times=[1.0, 0.5])
    with pytest.raises(ValueError, match="at least one Event"):
        solve_with_events(_const_rhs(1.0), jnp.array([0.0]), 1.0,
                          t0=0.0, t1=1.0, t_eval=None, events=[],
                          rtol=1e-9, atol=1e-11)


# --- AD through the evented solve --------------------------------------------

def test_grad_through_time_event_is_finite_and_correct():
    teval = jnp.array([1.0])

    def loss(scale):
        ev = Event(at_times=[0.5], apply=lambda t, y, a: y * scale)
        res = solve_with_events(_const_rhs(1.0), jnp.array([0.0]), 1.0,
                                t0=0.0, t1=1.0, t_eval=teval, events=[ev],
                                rtol=1e-10, atol=1e-12)
        return res.ys[-1, 0]

    # y(1) = scale*0.5 + 0.5, so d/dscale = 0.5.
    g = float(jax.grad(loss)(2.0))
    assert np.isfinite(g)
    assert g == pytest.approx(0.5, abs=1e-5)


# --- BatchReactor integration ------------------------------------------------

def test_batch_reactor_time_event(reactor, simple_model):
    teval = jnp.linspace(0.0, 2.0, 5)   # [0, 0.5, 1, 1.5, 2]
    # Halve A at t=1.0.
    ev = Event(at_times=[1.0], apply=lambda t, y, a: y.at[0].multiply(0.5),
               name="half")
    sol = reactor.solve(_A0(simple_model), (0.0, 2.0), teval, events=[ev])
    k = 0.1
    A = np.asarray(sol.C[:, 0])
    # Pre-reset analytic at the boundary, post-reset (halved) after.
    assert A[2] == pytest.approx(np.exp(-k * 1.0), abs=1e-4)          # t=1, pre
    assert A[3] == pytest.approx(0.5 * np.exp(-k * 1.5), abs=1e-4)    # t=1.5, post
    assert sol.events_log == [(1.0, "half")]


def test_time_event_coinciding_with_a_state_event_still_fires(simple_model):
    """A state event located at a time event's time (A crosses exp(-0.5) at
    t = 5, where a dose adds 10 to B) ends the segment a hair before it; the
    dose must still be applied. It used to be dropped: B(10) was 1 - exp(-1)."""
    reactor = BatchReactor(simple_model, SpatialConditions.uniform(T=293.15),
                           settings=aquakin.SolverSettings(rtol=1e-10))
    threshold = float(np.exp(-0.5))
    state = Event(cond_fn=lambda t, y, a: y[0] - threshold, direction=-1, name="state")
    dose = Event(at_times=[5.0], apply=lambda t, y, a: y.at[1].add(10.0), name="dose")
    sol = reactor.solve(_A0(simple_model), (0.0, 10.0), events=[state, dose])
    # The adaptive solve at rtol 1e-10, held two decades above it.
    assert float(sol.C[-1, 1]) == pytest.approx(1.0 - np.exp(-1.0) + 10.0, rel=1e-8)
    assert [name for _, name in sol.events_log] == ["state", "dose"]
    assert sol.events_log[0][0] == pytest.approx(5.0, abs=1e-6)


def test_a_new_cond_fn_gives_a_new_threshold(reactor, simple_model):
    """The documented way to change a state event's threshold between solves
    (a ``cond_fn`` must be pure, as it is compiled and reused): build a new
    function. ``A = exp(-k t)`` crosses 0.5 at ln 2 / k and 0.2 at ln 5 / k."""
    for threshold in (0.5, 0.2):
        ev = Event(cond_fn=lambda t, y, a, c=threshold: y[0] - c, direction=-1,
                   terminal=True, name="cross")
        sol = reactor.solve(_A0(simple_model), (0.0, 40.0), events=[ev])
        assert sol.events_log[0][0] == pytest.approx(np.log(1 / threshold) / 0.1, rel=1e-5)


def test_batch_reactor_plain_solve_unaffected(reactor, simple_model):
    """A solve without events still returns the plain (events_log=None) result."""
    sol = reactor.solve(_A0(simple_model), (0.0, 1.0), jnp.linspace(0.0, 1.0, 3))
    assert sol.events_log is None
    assert float(sol.C[-1, 0]) == pytest.approx(np.exp(-0.1), abs=1e-4)


def test_event_path_matches_plain_solve_identity_reset(reactor, simple_model):
    """A no-op (identity) reset must reproduce the plain solve point-for-point.

    The drift guard: the event path builds its RHS via the shared
    ``make_chemistry_rhs`` factory and integrates via the shared
    ``_run_diffeqsolve`` kernel -- the same two pieces the plain solve uses. An
    identity reset at an interior time forces the multi-segment + dense-save
    machinery yet must leave the trajectory unchanged, so any divergence in the
    RHS or solver setup between ``solve()`` and ``solve_with_events`` shows up
    here as a numeric mismatch. The tolerance is loose (~1e-4) because splitting
    the span at the event times legitimately changes where the adaptive
    controller places its steps (each segment restarts it), perturbing the
    interpolation/accumulation error at the solver's own rtol -- a real RHS or
    kernel divergence would be orders larger. The companion never-firing
    single-segment test pins the kernel tightly.
    """
    teval = jnp.linspace(0.0, 2.0, 9)
    plain = reactor.solve(_A0(simple_model), (0.0, 2.0), teval)
    ev = Event(at_times=[0.7, 1.4], apply=lambda t, y, a: y, name="noop")
    evented = reactor.solve(_A0(simple_model), (0.0, 2.0), teval, events=[ev])
    np.testing.assert_allclose(np.asarray(evented.C), np.asarray(plain.C),
                               rtol=1e-4, atol=1e-7)


def test_event_path_matches_plain_solve_never_firing_state_event(reactor, simple_model):
    """A state event that never crosses (so a single segment runs under a
    terminating diffrax.Event) must also match the plain solve -- pinning the
    ``has_root`` branch of the driver to the plain kernel."""
    teval = jnp.linspace(0.0, 2.0, 9)
    plain = reactor.solve(_A0(simple_model), (0.0, 2.0), teval)
    # A decays from 1 toward 0; this threshold at -1 is never reached.
    ev = Event(cond_fn=lambda t, y, a: y[0] + 1.0, direction=-1, name="never")
    evented = reactor.solve(_A0(simple_model), (0.0, 2.0), teval, events=[ev])
    assert evented.events_log == []
    np.testing.assert_allclose(np.asarray(evented.C), np.asarray(plain.C),
                               rtol=1e-6, atol=1e-9)


def test_batch_reactor_grad_through_event(reactor, simple_model):
    teval = jnp.array([2.0])

    def loss(scale):
        ev = Event(at_times=[1.0], apply=lambda t, y, a: y * scale)
        sol = reactor.solve(_A0(simple_model), (0.0, 2.0), teval, events=[ev])
        return sol.C[-1, 0]

    g = float(jax.grad(loss)(0.5))
    # A(2) = scale * e^{-k} * e^{-k} = scale e^{-2k}; d/dscale = e^{-0.2}.
    assert np.isfinite(g)
    assert g == pytest.approx(np.exp(-0.2), abs=1e-4)


def test_batch_reactor_time_event_solve_traces_under_jit(reactor, simple_model):
    """A time-event batch solve wrapped in ``jax.jit``, with the parameters
    traced and the save grid built inside the trace, gives the eager result and
    the closed form ``A = A0 exp(-k t)`` halved at the event."""
    ev = Event(at_times=[1.0], apply=lambda t, y, a: y.at[0].multiply(0.5), name="half")

    def trajectory(params):
        return reactor.solve(_A0(simple_model), (0.0, 2.0), jnp.linspace(0.0, 2.0, 5),
                             params=params, events=[ev]).C

    params = simple_model.default_parameters()
    eager = np.asarray(trajectory(params))
    np.testing.assert_allclose(np.asarray(jax.jit(trajectory)(params)), eager,
                               rtol=1e-12, atol=1e-15)
    t = np.linspace(0.0, 2.0, 5)
    expected = np.where(t <= 1.0, np.exp(-0.1 * t), 0.5 * np.exp(-0.1 * t))
    # The default reactor tolerances: the batch suite's 1e-4.
    np.testing.assert_allclose(eager[:, 0], expected, atol=1e-4)


def test_batch_time_unit_converts_event_times(reactor, simple_model):
    """``at_times`` is in the solve's ``time_unit``, and so is the event log."""
    # Model native unit is seconds (k = 0.1 1/s). Reset A to 1 at t = 1 min.
    ev = Event(at_times=[1.0], apply=lambda t, y, a: y.at[0].set(1.0), name="dose")
    sol = reactor.solve(_A0(simple_model), (0.0, 2.0), jnp.array([0.5, 1.0, 1.5, 2.0]),
                        time_unit="min", events=[ev])
    A = np.asarray(sol.C[:, 0])
    np.testing.assert_allclose(A, [np.exp(-3.0), np.exp(-6.0), np.exp(-3.0),
                                   np.exp(-6.0)], rtol=1e-3)
    np.testing.assert_allclose(np.asarray(sol.t), [0.5, 1.0, 1.5, 2.0])
    assert sol.events_log == [(pytest.approx(1.0), "dose")]
    assert sol.time_unit == "min"
    # The caller's Event is not modified by the unit conversion.
    assert ev.at_times == [1.0]


def test_batch_time_unit_state_event_sees_requested_time(reactor, simple_model):
    """``cond_fn`` receives ``t`` in the solve's ``time_unit``."""
    # Fires at t = 0.5 min (30 s), long before A crosses anything.
    ev = Event(cond_fn=lambda t, y, a: t - 0.5, direction=1, terminal=True)
    sol = reactor.solve(_A0(simple_model), (0.0, 2.0), time_unit="min", events=[ev])
    assert float(sol.t[-1]) == pytest.approx(0.5, abs=1e-6)
    assert sol.events_log[0][0] == pytest.approx(0.5, abs=1e-6)
    assert float(sol.C[-1, 0]) == pytest.approx(np.exp(-3.0), rel=1e-4)


def test_grad_through_time_event_with_time_unit(reactor, simple_model):
    """AD through a time event stays finite and correct with ``time_unit``."""

    def loss(scale):
        ev = Event(at_times=[0.5], apply=lambda t, y, a: y.at[0].add(scale))
        sol = reactor.solve(_A0(simple_model), (0.0, 1.0), jnp.array([1.0]),
                            time_unit="min", events=[ev])
        return sol.C[-1, 0]

    # A dose of ``scale`` at 0.5 min (30 s) decays for the remaining 30 s:
    # A(1 min) = e^{-6} + scale * e^{-3}; d/dscale = e^{-3}.
    g = float(jax.grad(loss)(0.5))
    assert np.isfinite(g)
    assert g == pytest.approx(np.exp(-3.0), rel=1e-3)


def test_terminal_event_without_t_eval_reports_stop_time(reactor, simple_model):
    """With ``t_eval=None`` a terminal event reports where the solve stopped."""
    ev = Event(cond_fn=lambda t, y, a: y[0] - 0.5, terminal=True, name="half")
    sol = reactor.solve(_A0(simple_model), (0.0, 100.0), events=[ev])
    t_half = np.log(2.0) / 0.1
    assert float(sol.t[-1]) == pytest.approx(t_half, abs=1e-5)
    assert float(sol.C[-1, 0]) == pytest.approx(0.5, abs=1e-6)


def test_time_event_at_t0_is_applied_and_logged():
    teval = jnp.array([0.0, 1.0])
    ev = Event(at_times=[0.0], apply=lambda t, y, a: y + 10.0, name="start")
    res = solve_with_events(_const_rhs(1.0), jnp.array([0.0]), 1.0,
                            t0=0.0, t1=1.0, t_eval=teval, events=[ev],
                            rtol=1e-9, atol=1e-11)
    # t_eval at t0 is the pre-reset initial state; the reset then acts.
    np.testing.assert_allclose(np.asarray(res.ys[:, 0]), [0.0, 11.0], atol=1e-6)
    assert res.log == [(0.0, "start")]
    res = solve_with_events(_const_rhs(1.0), jnp.array([0.0]), 1.0,
                            t0=0.0, t1=1.0, t_eval=None, events=[ev],
                            rtol=1e-9, atol=1e-11)
    assert float(res.ys[-1, 0]) == pytest.approx(11.0, abs=1e-6)
    assert res.log == [(0.0, "start")]


def test_time_event_at_t1_same_with_and_without_t_eval():
    """An event at exactly ``t1`` fires and is logged, and both output paths
    report the pre-reset value there."""
    ev = Event(at_times=[1.0], apply=lambda t, y, a: y + 10.0, name="end")
    kw = dict(t0=0.0, t1=1.0, events=[ev], rtol=1e-9, atol=1e-11)
    a = solve_with_events(_const_rhs(1.0), jnp.array([0.0]), 1.0,
                          t_eval=None, **kw)
    b = solve_with_events(_const_rhs(1.0), jnp.array([0.0]), 1.0,
                          t_eval=jnp.array([1.0]), **kw)
    assert float(a.ts[-1]) == float(b.ts[-1]) == 1.0
    assert float(a.ys[-1, 0]) == pytest.approx(1.0, abs=1e-6)
    assert float(b.ys[-1, 0]) == pytest.approx(1.0, abs=1e-6)
    assert a.log == b.log == [(1.0, "end")]



def test_terminal_time_event_at_t0_stops_before_integrating():
    """A terminal time event at exactly ``t0`` resets the initial state and
    ends the solve there: ``t_eval`` points after it hold the reset state, and
    ``t_eval=None`` reports ``t0`` with the pre-reset state."""
    ev = Event(at_times=[0.0], apply=lambda t, y, a: y + 10.0, terminal=True, name="stop")
    kw = dict(t0=0.0, t1=1.0, events=[ev], rtol=1e-9, atol=1e-11)
    a = solve_with_events(_const_rhs(1.0), jnp.array([0.0]), 1.0,
                          t_eval=jnp.array([0.0, 0.5, 1.0]), **kw)
    np.testing.assert_array_equal(np.asarray(a.ys[:, 0]), [0.0, 10.0, 10.0])
    assert a.log == [(0.0, "stop")]
    b = solve_with_events(_const_rhs(1.0), jnp.array([0.0]), 1.0, t_eval=None, **kw)
    assert float(b.ts[-1]) == 0.0 and float(b.ys[-1, 0]) == 0.0
    assert b.log == [(0.0, "stop")]

def test_unnamed_event_not_mutated():
    ev = Event(at_times=[0.5])
    res = solve_with_events(_const_rhs(1.0), jnp.array([0.0]), 1.0,
                            t0=0.0, t1=1.0, t_eval=None, events=[ev],
                            rtol=1e-9, atol=1e-11)
    assert res.log == [(0.5, "event0")]
    assert ev.name is None


def test_plant_time_unit_converts_event_times(cstr_plant):
    """``Plant.solve(time_unit=..., events=...)`` reads ``at_times`` in the
    requested unit and reports the event log in it."""
    plant = cstr_plant

    def ev(at):
        return Event(at_times=[at], apply=lambda t, y, a: y.at[0].set(5.0),
                     name="dose")

    native = plant.solve(t_span=(0.0, 120.0), t_eval=jnp.array([90.0, 120.0]),
                         events=[ev(60.0)])
    minutes = plant.solve(t_span=(0.0, 2.0), t_eval=jnp.array([1.5, 2.0]),
                          time_unit="min", events=[ev(1.0)])
    np.testing.assert_allclose(np.asarray(minutes.state),
                               np.asarray(native.state), rtol=1e-6, atol=1e-9)
    assert native.events_log == [(60.0, "dose")]
    assert minutes.events_log == [(pytest.approx(1.0), "dose")]


def _tank_closed_form(t, A0, B0):
    """The one-tank plant's state from ``(A0, B0)`` after a time ``t``.

    With dilution ``Q/V = 0.1`` and ``k = 0.1``, ``dA/dt = 0.1 (1 - A) - 0.1 A``
    gives ``A = 0.5 + c exp(-0.2 t)`` with ``c = A0 - 0.5``, and
    ``dB/dt = 0.1 A - 0.1 B`` gives ``B = 0.5 - c exp(-0.2 t) + d exp(-0.1 t)``
    with ``d = B0 - 0.5 + c``.
    """
    c = A0 - 0.5
    d = B0 - 0.5 + c
    A = 0.5 + c * np.exp(-0.2 * t)
    B = 0.5 - c * np.exp(-0.2 * t) + d * np.exp(-0.1 * t)
    return np.stack([A, B], axis=-1)


def test_plant_time_event_reset_matches_closed_form(cstr_plant):
    """A time event at ``t = 5`` resets the tank's ``A`` to 5. The trajectory
    follows the closed form from ``y0`` up to the event (the save at ``t = 5``
    reports the pre-reset value) and the closed form from the reset state
    after it, with ``B`` carried through the reset unchanged."""
    y0 = jnp.array([0.2, 0.0])
    ev = Event(at_times=[5.0], apply=lambda t, y, a: y.at[0].set(5.0),
               name="dose")
    teval = jnp.linspace(0.0, 10.0, 11)
    sol = cstr_plant.solve((0.0, 10.0), teval, y0=y0, events=[ev],
                           rtol=1e-9, atol=1e-12)

    assert sol.events_log == [(5.0, "dose")]
    t = np.asarray(teval)
    before = _tank_closed_form(t[:6], 0.2, 0.0)
    at_event = _tank_closed_form(5.0, 0.2, 0.0)
    after = _tank_closed_form(t[6:] - 5.0, 5.0, at_event[1])
    expected = np.concatenate([before, after])
    # An adaptive solve at rtol = 1e-9: two decades above it.
    np.testing.assert_allclose(np.asarray(sol.state), expected,
                               rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize("listed", [("late", "early"), ("early", "late")])
def test_plant_state_events_crossing_in_one_step_both_fire(cstr_plant, listed):
    """From ``(A, B) = (0.2, 0)``, ``B`` crosses its value at t = 3 and ``A``
    its value at t = 3.001, inside one step of the plant solve. Each event
    fires at its own root, the earlier first, whichever is listed first: B is
    reset to 0 at t = 3 (``A`` does not depend on ``B``, so its root stays
    put) and A to 0.2 at t = 3.001, and the tank at t = 4 is the closed form
    through both resets. The later-listed event used to be lost when it
    crossed first (#1651)."""
    t_early, t_late = 3.0, 3.001
    b = _tank_closed_form(t_early, 0.2, 0.0)[1]
    a = _tank_closed_form(t_late, 0.2, 0.0)[0]
    events = {
        "early": Event(cond_fn=lambda t, y, _: y[1] - b, direction=1,
                       apply=lambda t, y, _: y.at[1].set(0.0), name="early"),
        "late": Event(cond_fn=lambda t, y, _: y[0] - a, direction=1,
                      apply=lambda t, y, _: y.at[0].set(0.2), name="late"),
    }
    sol = cstr_plant.solve((0.0, 4.0), jnp.asarray([4.0]), y0=jnp.asarray([0.2, 0.0]),
                           events=[events[n] for n in listed], rtol=1e-8, atol=1e-11)
    assert [name for _, name in sol.events_log] == ["early", "late"]
    np.testing.assert_allclose([t for t, _ in sol.events_log], [t_early, t_late], rtol=1e-6)
    at_early = _tank_closed_form(t_early, 0.2, 0.0)
    at_late = _tank_closed_form(t_late - t_early, at_early[0], 0.0)
    expected = _tank_closed_form(4.0 - t_late, 0.2, at_late[1])
    # An adaptive solve at rtol = 1e-8 (whose steps span both roots): two
    # decades above it.
    np.testing.assert_allclose(np.asarray(sol.state[-1]), expected, rtol=1e-6)


def test_plant_events_reject_unsupported_integrator(cstr_plant):
    """The located-event segmented solve builds no coloured Jacobian, so an
    explicit ``colored_jacobian=True`` is rejected; an explicit default
    IntegratorConfig and a custom solver are accepted, and the solve through a
    never-resetting event follows the closed form with either."""
    import diffrax

    plant = cstr_plant
    ev = Event(at_times=[1.0])
    sol = plant.solve((0.0, 2.0), jnp.array([2.0]), y0=jnp.array([0.2, 0.0]),
                      events=[ev], rtol=1e-9, atol=1e-12,
                      integrator=aquakin.IntegratorConfig())
    assert sol.events_log == [(1.0, "event0")]
    # An adaptive solve at rtol = 1e-9: two decades above it.
    np.testing.assert_allclose(np.asarray(sol.state[-1]),
                               _tank_closed_form(2.0, 0.2, 0.0),
                               rtol=1e-7, atol=1e-10)
    with pytest.raises(ValueError, match="not supported"):
        plant.solve((0.0, 2.0), events=[ev],
                    integrator=aquakin.IntegratorConfig(colored_jacobian=True))
    custom = plant.solve((0.0, 2.0), jnp.array([2.0]), y0=jnp.array([0.2, 0.0]),
                         events=[ev], rtol=1e-9, atol=1e-12,
                         integrator=aquakin.IntegratorConfig(solver=diffrax.Kvaerno5()))
    np.testing.assert_allclose(np.asarray(custom.state[-1]),
                               _tank_closed_form(2.0, 0.2, 0.0),
                               rtol=1e-7, atol=1e-10)


def test_plant_event_resets_several_units_by_name(simple_model):
    """An event that resets two units at once through ``states_by_unit`` /
    ``initial_state(overrides=)``: in two tanks in series (each ``V = 100``,
    tank ``a`` fed ``Q = 10`` of ``A = 1``) a time event at ``t = 5`` sets
    ``a``'s ``A`` to 5 and ``b``'s ``B`` to 0, leaving the other entries. The
    plant is linear, ``y' = M y + f``, so the closed form on each side of the
    reset is ``y(t) = y* + exp(M t) (y(0) - y*)`` with ``y* = -M^-1 f``."""
    from scipy.linalg import expm

    from aquakin.plant import CSTRUnit, Plant
    from aquakin.plant.influent import InfluentSeries

    plant = Plant("two_tanks", time_unit="s")
    for name in ("a", "b"):
        plant.add_unit(CSTRUnit(name=name, model=simple_model, volume=100.0,
                                input_port_names=["inlet"],
                                conditions={"T": 293.15}))
    plant.add_influent("feed", InfluentSeries(
        t=jnp.asarray([0.0, 100.0]), Q=jnp.asarray([10.0, 10.0]),
        C=jnp.asarray([[1.0, 0.0], [1.0, 0.0]]), model=simple_model),
        to="a.inlet")
    plant.connect("a", "b")

    def reset(t, y, args):
        units = plant.states_by_unit(y)
        units["a"] = units["a"].at[0].set(5.0)
        units["b"] = units["b"].at[1].set(0.0)
        return plant.initial_state(overrides=units)

    y0 = plant.initial_state(overrides={"a": jnp.array([0.2, 0.0]),
                                        "b": jnp.array([0.1, 0.3])})
    ev = Event(at_times=[5.0], apply=reset, name="reset")
    teval = jnp.linspace(0.0, 10.0, 11)
    sol = plant.solve((0.0, 10.0), teval, y0=y0, events=[ev],
                      rtol=1e-9, atol=1e-12)
    assert sol.events_log == [(5.0, "reset")]

    # State order (A_a, B_a, A_b, B_b); dilution Q/V = 0.1 and k = 0.1.
    M = np.array([[-0.2, 0.0, 0.0, 0.0],
                  [0.1, -0.1, 0.0, 0.0],
                  [0.1, 0.0, -0.2, 0.0],
                  [0.0, 0.1, 0.1, -0.1]])
    y_star = -np.linalg.solve(M, np.array([0.1, 0.0, 0.0, 0.0]))

    def closed_form(t, start):
        return y_star + expm(M * t) @ (start - y_star)

    start = np.array([0.2, 0.0, 0.1, 0.3])
    t = np.asarray(teval)
    # The save at t = 5 reports the pre-reset value.
    before = [closed_form(ti, start) for ti in t[:6]]
    after_reset = closed_form(5.0, start)
    after_reset[0], after_reset[3] = 5.0, 0.0
    after = [closed_form(ti - 5.0, after_reset) for ti in t[6:]]
    expected = np.array(before + after)
    got = np.concatenate([np.asarray(sol.unit_state("a")),
                          np.asarray(sol.unit_state("b"))], axis=1)
    # An adaptive solve at rtol = 1e-9: two decades above it.
    np.testing.assert_allclose(got, expected, rtol=1e-7, atol=1e-10)


def test_state_event_step_budget_raises_friendly(simple_model):
    """A state-event (eager) solve that exhausts the integrator step budget must
    re-raise the friendly remedy message, not the raw equinox MaxStepsReached
    chatter -- the segmented eager solve is now wrapped like the plain solves."""
    fields = SpatialConditions.uniform(T=293.15).fields
    rhs = lambda t, y, p: simple_model.dCdt(y, p, fields, 0)
    C0 = _A0(simple_model)
    params = simple_model.default_parameters()
    # Fires only when A has all but vanished, so the solver keeps stepping over a
    # long span; a tiny max_steps exhausts the budget first.
    ev = Event(cond_fn=lambda t, y, args: y[0] - 1e-12)
    with pytest.raises(RuntimeError, match="integrator step budget"):
        solve_with_events(rhs, C0, params, t0=0.0, t1=1e8,
                          t_eval=jnp.array([1e8]), events=[ev],
                          rtol=1e-6, atol=1e-9, max_steps=4)


def test_an_events_solve_at_another_start_scale_compiles_nothing(reference_one_model, xla_compiles):
    """The default floor is scaled to the start (``state_scaled_atol``), and
    it reaches the compiled segment as a runtime argument: once one scale has
    compiled the segment, starts 1e-2, 1e-4 and 1e-6 times the reference reuse
    it (each used to compile its own), and each is still solved to ``rtol``:
    ``A = s exp(-k t)`` across an identity time event."""
    reactor = BatchReactor(reference_one_model, SpatialConditions.uniform(1, T=293.15))
    t_eval = jnp.linspace(0.0, 50.0, 11)
    events = [Event(at_times=[25.0])]
    reactor.solve(jnp.asarray([0.5, 0.0]), (0.0, 50.0), t_eval, events=events)  # warm up
    scales = (1e-2, 1e-4, 1e-6)
    xla_compiles.clear()
    sols = [
        reactor.solve(jnp.asarray([scale, 0.0]), (0.0, 50.0), t_eval, events=events)
        for scale in scales
    ]
    assert xla_compiles == []
    for scale, sol in zip(scales, sols, strict=True):
        exact = scale * np.exp(-0.1 * np.asarray(t_eval))
        # rtol 1e-6 accumulates to ~4e-5 over the span (#1501's measure).
        np.testing.assert_allclose(sol.C_named("A"), exact, rtol=2e-4, atol=0)


# --- one crossing, one firing (#1909) -----------------------------------------

#: A falling through 0.5, as a downward, an upward and an either-way crossing.
_FALLS = {-1: lambda t, y, a: y[0] - 0.5, 1: lambda t, y, a: 0.5 - y[0],
          0: lambda t, y, a: y[0] - 0.5}


def _dose_B(t, y, a):
    return y.at[1].add(10.0)


@pytest.mark.parametrize("direction", [-1, 1, 0])
def test_a_reset_that_leaves_the_condition_alone_fires_once(reactor, direction):
    """A falls through 0.5 once and each solve doses 10 of B there. The next
    segment starts at the located root, a round-off before or past the
    threshold, and used to cross it again: the dose went in twice for one start
    in ten, and the upward form mostly ended in the runaway error. Whether a
    start did so is down to round-off, so many are tried."""
    ev = Event(cond_fn=_FALLS[direction], direction=direction, apply=_dose_B)
    for A0 in np.linspace(0.8, 3.0, 40):
        sol = reactor.solve(jnp.array([A0, 0.0]), (0.0, 40.0), events=[ev])
        assert [t for t, _ in sol.events_log] == [
            pytest.approx(10.0 * np.log(A0 / 0.5), rel=1e-4)], A0
        assert float(sol.C[-1, 1]) == pytest.approx(10.0 + A0 * (1 - np.exp(-4.0)), rel=1e-4), A0


def test_a_plant_event_that_leaves_the_condition_alone_fires_once(cstr_plant):
    """The same on a plant: the tank starts above its steady 0.5 in A and falls
    through 0.6 once."""
    ev = Event(cond_fn=lambda t, y, _: 0.6 - y[0], direction=1, apply=_dose_B)
    for A0 in np.linspace(0.8, 3.0, 20):
        sol = cstr_plant.solve((0.0, 30.0), y0=jnp.asarray([A0, 0.0]), events=[ev])
        # A(t) = 0.5 + (A0 - 0.5) exp(-0.2 t).
        assert [t for t, _ in sol.events_log] == [
            pytest.approx(5.0 * np.log((A0 - 0.5) / 0.1), rel=1e-3)], A0


def test_an_event_fires_again_on_each_new_crossing():
    """Judged from just past its threshold after it fires, an event still sees
    the condition come back and cross again. ``y = sin t`` rises through 0.5 at
    pi/6 + 2 pi n, with a reset that counts the crossings in another entry."""
    ev = Event(cond_fn=lambda t, y, a: y[0] - 0.5, direction=1,
               apply=lambda t, y, a: y.at[2].add(1.0))
    res = solve_with_events(lambda t, y, a: jnp.array([y[1], -y[0], 0.0]),
                            jnp.array([0.0, 1.0, 0.0]), None, t0=0.0, t1=20.0, t_eval=None,
                            events=[ev], rtol=1e-9, atol=1e-11, max_segments=20)
    np.testing.assert_allclose([t for t, _ in res.log],
                               np.pi / 6 + 2 * np.pi * np.arange(4), rtol=1e-6)
    assert float(res.ys[-1, 2]) == 4.0


def test_a_fired_event_put_back_by_another_events_reset_fires_again(reactor):
    """A falls to 0.5, which doses B only. A timed reset at t = 10 lifts A back
    to 1, and the event fires at the next crossing too, at its own threshold."""
    low = Event(cond_fn=_FALLS[-1], direction=-1, apply=_dose_B, name="low")
    refill = Event(at_times=[10.0], apply=lambda t, y, a: y.at[0].set(1.0), name="refill")
    sol = reactor.solve(jnp.array([1.0, 0.0]), (0.0, 19.0), events=[low, refill])
    assert [name for _, name in sol.events_log] == ["low", "refill", "low"]
    np.testing.assert_allclose([t for t, _ in sol.events_log],
                               [10 * np.log(2), 10.0, 10 + 10 * np.log(2)], rtol=1e-4)


def test_a_fired_event_does_not_fire_again_with_the_next_event(reactor):
    """An event whose reset left it at its threshold must not count as crossed
    when another event stops the solve later (the driver looks for every event
    that crossed since the segment's start)."""
    dose = Event(cond_fn=_FALLS[-1], direction=-1, apply=_dose_B, name="dose")
    end = Event(cond_fn=lambda t, y, a: y[0] - 0.3, direction=-1, terminal=True, name="end")
    for A0 in np.linspace(0.8, 3.0, 20):
        sol = reactor.solve(jnp.array([A0, 0.0]), (0.0, 40.0), events=[dose, end])
        assert [name for _, name in sol.events_log] == ["dose", "end"], A0


def test_a_reset_back_to_the_near_side_keeps_firing(reactor):
    """A refill that lifts A to 1 each time it reaches 0.5 fires every ln 2 / k."""
    ev = Event(cond_fn=_FALLS[-1], direction=-1, apply=lambda t, y, a: y.at[0].set(1.0))
    sol = reactor.solve(jnp.array([1.0, 0.0]), (0.0, 40.0), events=[ev])
    np.testing.assert_allclose([t for t, _ in sol.events_log],
                               10 * np.log(2) * np.arange(1, 6), rtol=1e-3)


def test_a_reset_onto_the_threshold_acts_once_and_does_not_hold_the_state(reactor):
    """As documented, an event is no limiter: clamping B to 0.5 as it rises
    through it is one crossing, and B goes on to its unclamped value."""
    ev = Event(cond_fn=lambda t, y, a: y[1] - 0.5, direction=1,
               apply=lambda t, y, a: y.at[1].min(0.5))
    sol = reactor.solve(jnp.array([2.0, 0.0]), (0.0, 40.0), events=[ev])
    assert len(sol.events_log) == 1
    assert float(sol.C[-1, 1]) == pytest.approx(2.0 * (1 - np.exp(-4.0)), rel=1e-4)


def test_an_either_way_event_fires_at_each_crossing_up_and_down():
    """``y = sin t`` crosses 0.5 upward at pi/6 and downward at 5 pi/6, every
    turn; an event with no direction fires once at each."""
    ev = Event(cond_fn=lambda t, y, a: y[0] - 0.5, apply=lambda t, y, a: y.at[2].add(1.0))
    res = solve_with_events(lambda t, y, a: jnp.array([y[1], -y[0], 0.0]),
                            jnp.array([0.0, 1.0, 0.0]), None, t0=0.0, t1=16.0, t_eval=None,
                            events=[ev], rtol=1e-9, atol=1e-11, max_segments=20)
    turns = 2 * np.pi * np.arange(3)
    expected = np.sort(np.concatenate([turns + np.pi / 6, turns + 5 * np.pi / 6]))
    np.testing.assert_allclose([t for t, _ in res.log], expected[expected < 16.0], rtol=1e-6)
    assert float(res.ys[-1, 2]) == len(res.log)


@pytest.mark.parametrize("rate", [1.0, -1.0])
def test_leaving_the_threshold_it_starts_on_does_not_fire_an_either_way_event(rate):
    """``y = rate sin t`` starts exactly on the threshold 0 and leaves it
    upward or downward: the event fires at its next crossing, at pi, not at 0.
    The second starts elsewhere and is put on its threshold by a timed reset."""
    ev = Event(cond_fn=lambda t, y, a: y[0], apply=lambda t, y, a: y.at[2].add(1.0))
    rhs = lambda t, y, a: jnp.array([y[1], -y[0], 0.0])
    kw = dict(t0=0.0, t_eval=None, rtol=1e-9, atol=1e-11, max_segments=20)
    res = solve_with_events(rhs, jnp.array([0.0, rate, 0.0]), None, t1=4.0, events=[ev], **kw)
    np.testing.assert_allclose([t for t, _ in res.log], [np.pi], rtol=1e-6)
    onto = Event(at_times=[1.0], apply=lambda t, y, a: jnp.array([0.0, rate, 0.0]), name="onto")
    res = solve_with_events(rhs, jnp.array([1.0, 0.0, 0.0]), None, t1=5.0, events=[ev, onto], **kw)
    assert [name for _, name in res.log] == ["onto", "event0"]
    assert res.log[1][0] == pytest.approx(1.0 + np.pi, rel=1e-6)


def test_a_boolean_condition_beside_a_threshold_is_not_shifted(reactor):
    """A boolean condition has no threshold to shift: one that stops the solve
    works beside an event that fired before it."""
    dose = Event(cond_fn=_FALLS[-1], direction=-1, apply=_dose_B, name="dose")
    dosed = Event(cond_fn=lambda t, y, a: y[1] > 10.7, direction=1, terminal=True, name="dosed")
    sol = reactor.solve(jnp.array([1.0, 0.0]), (0.0, 40.0), events=[dose, dosed])
    assert [name for _, name in sol.events_log] == ["dose", "dosed"]


# --- times told apart by the length of the run (#2054) ----------------------------


def _dosed_decay(unit, t_eval, doses, t0=0.0):
    """``y' = -0.1 y / unit`` from 1 over 20 ``unit``, one unit of ``y`` dosed at
    each of ``doses``; the times are given in ``unit`` from ``t0``."""
    dose = Event(at_times=[t0 + d * unit for d in doses], apply=lambda t, y, p: y + 1.0)
    return solve_with_events(
        lambda t, y, p: -0.1 * y / unit, y0=jnp.array([1.0]), args=None, t0=t0, t1=t0 + 20.0 * unit,
        t_eval=t0 + jnp.asarray(t_eval) * unit, events=[dose], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("unit", [1.0, 1e-6, 1e-9, 1e-12])
def test_the_doses_of_a_short_run_are_not_merged(unit):
    """Runs of 20 s to 20 ps whose numbers are the same but for the unit of time:
    a dose at 1/40 of the run is neither moved to its start nor left out."""
    res = _dosed_decay(unit, [5.0, 20.0], [0.5, 10.0])
    decay = lambda t: np.exp(-0.1 * t)
    np.testing.assert_allclose([t / unit for t, _ in res.log], [0.5, 10.0], rtol=1e-12)
    right = [decay(5.0) + decay(4.5), decay(20.0) + decay(19.5) + decay(10.0)]
    np.testing.assert_allclose(np.asarray(res.ys[:, 0]), right, rtol=1e-7)


def test_a_sample_just_after_a_dose_in_a_short_run_sees_it():
    """0.5 ns after a dose at the middle of a run of 1 ms."""
    unit = 1e-3 / 20.0
    res = _dosed_decay(unit, [10.0 + 5e-10 / unit], [10.0])
    assert float(res.ys[0, 0]) == pytest.approx(np.exp(-1.0) + 1.0, rel=1e-5)


def test_an_output_time_on_a_dose_far_from_zero_reports_the_state_before_it():
    """A run of 1e-3 at t = 1e6, where a time is rounded by more than 1e-9 of the
    run: an output time on the dose, a rounding away from it, is still on it."""
    unit, t0 = 1e-3 / 20.0, 1.0e6
    dose = t0 + 10.0 * unit
    res = _dosed_decay(unit, [(np.nextafter(dose, np.inf) - t0) / unit], [10.0], t0=t0)
    assert float(res.ys[0, 0]) == pytest.approx(np.exp(-1.0), rel=1e-4)


@pytest.mark.parametrize("order", [3, 5])
@pytest.mark.parametrize("side", [-np.inf, np.inf])
def test_an_output_time_a_rounding_from_a_dose_is_on_it(order, side):
    """An output time and a dose computed two ways can differ by a rounding. A
    solver of order 5 steps onto the output times, and used to stop on the step
    from the dose to one just past it."""
    dose = Event(at_times=[10.0], apply=lambda t, y, p: y + 1.0)
    res = solve_with_events(
        lambda t, y, p: -0.1 * y, y0=jnp.array([1.0]), args=None, t0=0.0, t1=20.0,
        t_eval=jnp.array([np.nextafter(10.0, side), 20.0]), events=[dose], rtol=1e-9, atol=1e-12,
        order=order)
    right = [np.exp(-1.0), np.exp(-2.0) + np.exp(-1.0)]
    np.testing.assert_allclose(np.asarray(res.ys[:, 0]), right, rtol=1e-7)
