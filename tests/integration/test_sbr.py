"""Sequencing batch reactor: cyclic phase scheduling, variable volume, settling.

The SBR cycles fill -> react -> settle -> decant -> idle in one tank, with the
volume rising on fill and falling on decant, the biology reacting throughout,
aeration switched per phase, and the settle phase clarifying the decanted
effluent. Phase transitions are located events the plant lands on exactly.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import (
    InterfaceSettling,
    LayeredSettling,
    SBRPhase,
    SBRUnit,
)
from aquakin.plant.influent import InfluentExpression, InfluentSeries
from aquakin.plant.plant import Plant
from aquakin.plant.streams import Stream
from aquakin.plant.units import FlowContext
from tests.conftest import SMALL_SBR_CONTINUOUS_Q, SMALL_SBR_FILL_ONLY_Q

_PARTS = ["XI", "XS", "XB_H", "XB_A", "XP", "XND"]


def _phases():
    return [
        SBRPhase("fill", 0.10, feed=True),
        SBRPhase("react", 0.30, kla=240.0),
        SBRPhase("settle", 0.10, settle=True),
        SBRPhase("decant", 0.10, decant=True),
        SBRPhase("idle", 0.05),
    ]


def _sbr(asm1, settling=None, **kw):
    settling = settling or InterfaceSettling(v_settle=400.0, area=200.0)
    return SBRUnit("sbr", asm1, _phases(), full_volume=1000.0, feed_flow=5000.0,
                   decant_flow=5000.0, settling=settling,
                   particulate_species=_PARTS, initial_fraction=0.5,
                   conditions={"T": 293.15}, feed="batch", **kw)


#: 5000 m3/d during the 0.1 d fill of each 0.65 d cycle, nothing otherwise.
_FILL_ONLY_Q = "5000*(1 - step(mod(t, 0.65) - 0.1))"


def _plant(asm1, sbr):
    p = Plant("sbr_plant", time_unit="d")
    p.add_unit(sbr)
    p.add_influent("feed", InfluentExpression(
        asm1, Q=_FILL_ONLY_Q, composition=dict(SS=200.0, SNH=40.0, XS=150.0, XB_H=50.0)),
        to="sbr.feed")
    return p


# --- construction / validation ---------------------------------------------

def test_state_layout(asm1):
    sbr = _sbr(asm1)
    assert sbr.state_size == asm1.n_species + 1 + 2   # C + V + 2 settling states
    s0 = sbr.initial_state()
    assert s0.shape == (sbr.state_size,)
    assert float(s0[asm1.n_species]) == pytest.approx(500.0)   # initial_fraction*V


def test_spec_validation(asm1):
    with pytest.raises(ValueError, match="at least one phase"):
        SBRUnit("s", asm1, [], 1000.0, 1.0, 1.0,
                InterfaceSettling(1.0, 1.0), conditions={"T": 293.15}, feed="batch")
    with pytest.raises(ValueError, match="durations must be > 0"):
        SBRUnit("s", asm1, [SBRPhase("p", 0.0)], 1000.0, 1.0, 1.0,
                InterfaceSettling(1.0, 1.0), conditions={"T": 293.15}, feed="batch")
    with pytest.raises(ValueError, match="initial_fraction"):
        SBRUnit("s", asm1, _phases(), 1000.0, 1.0, 1.0,
                InterfaceSettling(1.0, 1.0), particulate_species=_PARTS,
                initial_fraction=1.5, conditions={"T": 293.15}, feed="batch")
    with pytest.raises(ValueError, match="missing required condition values"):
        SBRUnit("s", asm1, _phases(), 1000.0, 1.0, 1.0,
                InterfaceSettling(1.0, 1.0), feed="batch")
    with pytest.raises(ValueError, match="particulate species"):
        SBRUnit("s", asm1, _phases(), 1000.0, 1.0, 1.0,
                InterfaceSettling(1.0, 1.0), particulate_species=["NOPE"],
                conditions={"T": 293.15}, feed="batch")


@pytest.mark.parametrize("named", [None, []])
@pytest.mark.parametrize("model_name", ["asm1", "asm3"])
def test_unnamed_particulates_are_the_models_particulates(request, model_name, named):
    """Left unnamed (or an empty list, as a saved spec writes it), the settling
    model clarifies every species the model marks particulate: at a clarity of
    0.8 the decant draws them at 0.2 of the bulk and the solubles at the bulk.

    The empty default once settled nothing, so the decant drew mixed liquor.
    """
    from aquakin.core.phases import particulate_species

    model = request.getfixturevalue(model_name)
    kw = {} if named is None else {"particulate_species": named}
    sbr = SBRUnit("sbr", model, _phases(), full_volume=1000.0, feed_flow=5000.0,
                  decant_flow=5000.0, settling=InterfaceSettling(v_settle=400.0, area=200.0),
                  initial_fraction=0.5, conditions={"T": 293.15}, feed="batch",
                  oxygen_species="SO" if "SO" in model.species_index else "SO2", **kw)
    n = model.n_species
    C = jnp.full((n,), 100.0)
    state = sbr.initial_state().at[:n].set(C).at[n + 1].set(0.8).at[n + 2].set(0.2)  # settled to 0.8
    feed = {"feed": Stream(Q=jnp.asarray(0.0), C=model.default_concentrations(), model=model)}
    out = sbr.compute_outputs(jnp.asarray(0.55), state, feed, model.default_parameters())
    particulate = np.isin(model.species, particulate_species(model))
    assert particulate.any() and not particulate.all()
    expected = np.where(particulate, 20.0, 100.0)
    np.testing.assert_allclose(np.asarray(out["effluent"].C), expected, rtol=1e-12)


def test_cycle_events_at_phase_boundaries(asm1):
    sbr = _sbr(asm1)                                  # period 0.65
    evs = sbr.cycle_events(0.0, 1.3)
    assert len(evs) == 1
    times = evs[0].at_times
    # phase starts within a cycle: 0.1, 0.4, 0.5, 0.6 (and the next cycle's 0.65).
    assert 0.1 in times and 0.4 in times and 0.5 in times and 0.6 in times
    assert 0.65 in times and 1.15 in times
    # a sub-phase span has no interior boundary
    assert sbr.cycle_events(0.0, 0.05) == []


# --- the cycle: volume + clarification --------------------------------------
#
# These run real event-driven plant solves. Like the other whole-plant solves
# (test_bsm1/test_bsm2_dynamic/test_biofilm) they are marked ``slow`` so they run
# on the merge-only, pytest-split-sharded job that bounds per-process memory; on
# the unsharded ``-n auto`` fast gate their accumulated XLA compilation cache +
# live JAX buffers push the hosted runner into an OOM reclaim. The cheap
# construction / unit-level tests above and below stay on the fast gate.

# The save grids the cycle tests read. All three come from one solve of the same
# plant over (0, 1.3) on their union: the event solver integrates each segment
# with an adaptive step sequence that does not depend on ``t_eval`` and reads
# every save point independently from that segment's dense output (or its exact
# end state), so each grid's rows are the values its own solve would give.
_GRID_VOLUME = jnp.linspace(0.005, 1.295, 80)
_GRID_EVENT_ALIGNED = jnp.linspace(0.0, 1.3, 131)  # hits 0.1, 0.4, ...
# A fine grid with several interior samples inside each decant phase
# ([0.5, 0.6) and [1.15, 1.25)), none relying on a phase boundary.
_GRID_DECANT = jnp.linspace(0.0, 1.3, 261)


@pytest.fixture(scope="module")
def cycle_run(asm1):
    """The default SBR plant solved once over two cycles on the union of the
    cycle tests' save grids.

    Returns a function ``on(grid) -> (plant, sol)`` giving the plant and the
    solution restricted to the rows of ``grid``.
    """
    p = _plant(asm1, _sbr(asm1))
    grids = [np.asarray(g) for g in (_GRID_VOLUME, _GRID_EVENT_ALIGNED, _GRID_DECANT)]
    t_all = np.unique(np.concatenate(grids))
    sol = p.solve(t_span=(0.0, 1.3), t_eval=jnp.asarray(t_all))

    def on(grid):
        grid = np.asarray(grid)
        idx = np.searchsorted(t_all, grid)
        assert np.array_equal(t_all[idx], grid)   # every point is in the union
        return p, dataclasses.replace(sol, t=sol.t[idx], state=sol.state[idx])

    return on


@pytest.mark.slow
def test_volume_cycles_fill_and_decant(asm1, cycle_run):
    _, sol = cycle_run(_GRID_VOLUME)
    V = np.asarray(sol.state[:, asm1.n_species])
    assert np.all(np.isfinite(np.asarray(sol.state)))
    assert V.max() == pytest.approx(1000.0, abs=5.0)   # fills to full
    assert V.min() == pytest.approx(500.0, abs=5.0)    # decants back to the heel


@pytest.mark.slow
def test_event_aligned_save_grid_follows_the_volume_closed_form(asm1, cycle_run):
    """A save grid that lands exactly on phase-boundary event times reads the
    segment-endpoint emission, not a dense edge-evaluation: every row is finite
    and the volume equals its piecewise-linear closed form there too."""
    p, sol = cycle_run(_GRID_EVENT_ALIGNED)
    assert np.all(np.isfinite(np.asarray(sol.state)))
    V = np.asarray(sol.state[:, asm1.n_species])
    # dV/dt is piecewise constant between located events; the implicit solve
    # (default rtol 1e-6, coupled to the stiff biology) holds V to ~1e-5 of
    # it, so the check is two decades above the solve's rtol. A 1% error in
    # the fill or decant flow moves V by 2e-2.
    np.testing.assert_allclose(V, _volume_closed_form(p.units["sbr"], _GRID_EVENT_ALIGNED),
                               rtol=1e-4)
    assert sol.events_log and len(sol.events_log) >= 8   # phase switches logged


@pytest.mark.slow
def test_decant_is_clarified(asm1, cycle_run):
    """*Every* decant draw -- not just the phase boundary -- is clarified: the
    particulates stay far below the bulk throughout the decant, and solubles pass
    through unchanged. Sampling the whole decant span (not one grid-lucky point)
    is what pins that clarity is held across the draw, rather than washed out by
    re-mixing once the quiescent decant begins."""
    p, sol = cycle_run(_GRID_DECANT)
    eff = p.stream(sol, "sbr.effluent")
    q = np.asarray(eff.Q)
    decant = np.where(q > 1e-6)[0]
    assert decant.size >= 6                                          # multiple draws
    xbh, ss = asm1.species_index["XB_H"], asm1.species_index["SS"]
    for i in decant:
        i = int(i)
        # particulates clarified at every decant instant (held across the draw)
        assert float(eff.C[i, xbh]) < 0.1 * float(sol.state[i, xbh])
        # solubles unchanged (they do not settle)
        assert float(eff.C[i, ss]) == pytest.approx(
            float(sol.state[i, ss]), rel=1e-3)


@pytest.mark.slow
def test_layered_settling_solves_finite(asm1):
    sbr = _sbr(asm1, settling=LayeredSettling(n_layers=4, v_settle=400.0, area=200.0))
    assert sbr.state_size == asm1.n_species + 1 + 4
    p = _plant(asm1, sbr)
    sol = p.solve(t_span=(0.0, 1.3), t_eval=jnp.linspace(0.0, 1.3, 131))
    assert np.all(np.isfinite(np.asarray(sol.state)))
    eff = p.stream(sol, "sbr.effluent")
    q = np.asarray(eff.Q)
    i = int(np.where(q > 1e-6)[0][0])
    xbh = asm1.species_index["XB_H"]
    assert float(eff.C[i, xbh]) < float(sol.state[i, xbh])          # clarified


# --- a small SBR in the fast tier ---------------------------------------------
#
# The cycle tests above solve ASM1 and are ``slow``. This SBR runs the same
# event-driven fill / react / settle / decant / idle cycle on the two-species
# A -> B decay model (in seconds, B taken as the settling particulate), which
# compiles and solves in seconds, so the fast gate exercises the SBR solve and
# its gradient too (the plant is `make_small_sbr_plant`, in `tests/conftest.py`).

def _volume_closed_form(sbr, t):
    """The SBR's liquid volume from its schedule alone: the initial heel, rising
    at ``feed_flow`` through each fill phase and falling at ``decant_flow``
    through each decant phase, constant otherwise (piecewise linear in t)."""
    t = np.asarray(t, dtype=float)
    durations = np.array([p.duration for p in sbr.phases])
    starts = np.concatenate([[0.0], np.cumsum(durations)])
    period = starts[-1]
    n_cycles, tau = np.divmod(t, period)
    V = np.full_like(t, sbr.initial_fraction * sbr.full_volume)
    for k, phase in enumerate(sbr.phases):
        rate = sbr.feed_flow * phase.feed - sbr.decant_flow * phase.decant
        in_phase = np.clip(tau - starts[k], 0.0, durations[k])
        V += rate * (n_cycles * durations[k] + in_phase)
    return V


#: The save grid every shared small-SBR run is solved on (one grid, so runs of
#: one plant share its compiled solve): two 27 s cycles every 0.01 s.
_FEED_GRID = np.linspace(0.0, 54.0, 5401)


def _every(sol, step, t_end=54.0):
    """``sol``, saved on ``_FEED_GRID``, at every ``step`` seconds up to ``t_end``."""
    rows = np.arange(0, round(t_end / 0.01) + 1, round(step / 0.01))
    return dataclasses.replace(sol, t=sol.t[rows], state=sol.state[rows])


def _solve_on_feed_grid(plant, y0=None, t_eval=_FEED_GRID):
    return plant.solve(t_span=(0.0, float(t_eval[-1])), t_eval=jnp.asarray(t_eval), y0=y0,
                       rtol=1e-8, atol=1e-10)


@pytest.fixture(scope="module")
def feed_mode_run(make_small_sbr_plant):
    """``run(feed) -> (plant, solution)``: the small SBR over two cycles in that
    feed mode, on ``_FEED_GRID``, solved once for the module when first asked
    for. The tests read the solution, or solve the plant again (which reuses its
    compiled solve); none changes either."""
    runs = {}

    def run(feed):
        if feed not in runs:
            p = make_small_sbr_plant(feed)
            runs[feed] = p, _solve_on_feed_grid(p)
        return runs[feed]

    return run


def test_small_sbr_volume_follows_fill_and_decant(sbr_model, feed_mode_run):
    """Over one cycle the small SBR's volume equals its piecewise-linear closed
    form at every save point, the phase boundaries included; the decant is
    clarified (B, the particulate, well below the bulk) while A passes through."""
    p, run = feed_mode_run("batch")
    sol = _every(run, 0.5, t_end=27.0)            # on every boundary
    t = np.asarray(sol.t)
    V = np.asarray(sol.state[:, sbr_model.n_species])
    # dV/dt is piecewise constant between located events; the implicit solve
    # reproduces the closed form to within its tolerance (rtol 1e-8).
    np.testing.assert_allclose(V, _volume_closed_form(p.units["sbr"], t), rtol=1e-6)
    assert V.max() == pytest.approx(p.units["sbr"].full_volume) and V[-1] == pytest.approx(50.0)

    eff = p.stream(sol, "sbr.effluent")
    decant = np.where(np.asarray(eff.Q) > 0.0)[0]
    assert decant.size >= 8                       # the decant phase is sampled
    a, b = sbr_model.species_index["A"], sbr_model.species_index["B"]
    C = np.asarray(sol.state)
    C_eff = np.asarray(eff.C)
    assert np.all(C_eff[decant, b] < 0.5 * C[decant, b])
    np.testing.assert_allclose(C_eff[decant, a], C[decant, a], rtol=1e-12)


@pytest.fixture(scope="module")
def settle_decant_loss(sbr_model, make_small_sbr_plant):
    """``(loss, k0, fd)``: A + 2B at the end of the decant as a function of the
    rate constant, from a full tank through the settle and decant phases, the
    rate constant's value, and the loss's central finite difference there."""
    p = make_small_sbr_plant()
    base = p.default_parameters()
    a, b = sbr_model.species_index["A"], sbr_model.species_index["B"]
    full = p.units["sbr"].initial_state().at[sbr_model.n_species].set(p.units["sbr"].full_volume)
    y0 = p.initial_state(overrides={"sbr": full})

    def loss(k):
        sol = p.solve(t_span=(15.0, 25.0), t_eval=jnp.array([25.0]),
                      params=base.at[0].set(k), y0=y0, rtol=1e-10, atol=1e-12)
        return sol.state[-1, a] + 2.0 * sol.state[-1, b]

    k0 = float(base[0])
    h = 1e-4 * k0
    return loss, k0, (float(loss(k0 + h)) - float(loss(k0 - h))) / (2.0 * h)


def test_small_sbr_grad_through_settle_and_decant_matches_finite_difference(settle_decant_loss):
    """d(A + 2B at the end of the decant)/dk from a full tank through the settle
    and decant phases (two located-event segments, the settling state and the
    clarified draw) matches a central finite difference."""
    loss, k0, fd = settle_decant_loss
    g = float(jax.grad(loss)(k0))
    # Central difference: O(h^2) ~ 1e-8 relative truncation, plus the solver's
    # 1e-10 tolerance over a 1e-4 step, ~1e-6.
    assert g == pytest.approx(fd, rel=1e-5)
    assert g != 0.0


def test_small_sbr_solve_traces_under_jit_and_matches_eager(sbr_model, make_small_sbr_plant):
    """A whole-cycle SBR solve wrapped in ``jax.jit`` -- the default ``y0``,
    traced parameters and a save grid built inside the trace -- traces and gives
    the eager solve's trajectory (one computation compiled whole instead of
    segment by segment, so they agree to rounding)."""
    p = make_small_sbr_plant()
    base = p.default_parameters()

    def trajectory(params):
        return p.solve(t_span=(0.0, 27.0), t_eval=jnp.linspace(0.0, 27.0, 55),
                       params=params).state

    eager = trajectory(base)
    np.testing.assert_allclose(np.asarray(jax.jit(trajectory)(base)), np.asarray(eager),
                               rtol=1e-10, atol=1e-12)
    # The jitted cycle is the SBR cycle: the volume follows its closed form
    # (an adaptive solve at the default rtol = 1e-6: two decades above it).
    np.testing.assert_allclose(np.asarray(eager[:, sbr_model.n_species]),
                               _volume_closed_form(p.units["sbr"], np.linspace(0.0, 27.0, 55)),
                               rtol=1e-4)


def test_small_sbr_jitted_gradient_matches_finite_difference(settle_decant_loss):
    """``jax.jit(jax.grad(...))`` of the settle + decant loss of the
    finite-difference test above (a save grid built inside the trace) matches a
    central finite difference of the eager loss. (About 15 s, like that test:
    the cost is compiling the reverse pass through the stiff solve, and this is
    the fast tier's only check that a jitted SBR gradient traces.)"""
    loss, k0, fd = settle_decant_loss
    # As in the finite-difference test above: O(h^2) truncation plus the
    # solver's 1e-10 tolerance over a 1e-4 step, ~1e-6.
    assert float(jax.jit(jax.grad(loss))(k0)) == pytest.approx(fd, rel=1e-5)


# --- the feed modes (#857) ------------------------------------------------------
#
# The small SBR (tests/conftest.py) in each mode: a fill-only influent for
# batch, the same 50 m3 per 27 s cycle arriving continuously for continuous and
# storage (a 60 m3 holding volume, half full, drawn at 10 m3/s during the 5 s
# fill).

def _fill_time(t, start, duration, period):
    """Time spent inside the phase ``[start, start + duration)`` of each cycle
    up to each ``t`` (closed form)."""
    n_cycles, tau = np.divmod(np.asarray(t, dtype=float), period)
    return n_cycles * duration + np.clip(tau - start, 0.0, duration)


def test_omitting_the_feed_mode_raises_and_lists_the_modes(sbr_model):
    """An SBR has no default feed mode: leaving it out, or naming another, is
    refused with the three modes listed; following the message (naming one)
    builds the unit."""
    args = ("s", sbr_model, [SBRPhase("fill", 1.0, feed=True)], 100.0, 1.0, 1.0,
            InterfaceSettling(1.0, 1.0))
    kw = {"conditions": {"T": 293.15}}
    for feed in (None, "pump"):
        with pytest.raises(ValueError, match=r"'continuous' \(.*\); 'storage' \(.*\); "
                                             r"'batch' \(.*\)") as err:
            SBRUnit(*args, **kw, feed=feed)
        assert ("needs a feed mode" if feed is None else "is not a feed mode") in str(err.value)
    assert SBRUnit(*args, **kw, feed="batch").feed_flow == 1.0


def test_a_feed_mode_refuses_the_settings_it_does_not_use(sbr_model):
    """feed_flow does not apply to a continuous feed, a storage or batch feed
    needs it, and only a storage feed takes the holding-volume settings."""
    phases = [SBRPhase("fill", 1.0, feed=True)]

    def build(feed, feed_flow, **kw):
        return SBRUnit("s", sbr_model, phases, 100.0, feed_flow, 1.0,
                       InterfaceSettling(1.0, 1.0), conditions={"T": 293.15}, feed=feed, **kw)

    with pytest.raises(ValueError, match="feed_flow does not apply"):
        build("continuous", 1.0)
    with pytest.raises(ValueError, match="feed_flow must be a positive number; got None"):
        build("batch", None)
    with pytest.raises(ValueError, match="storage_volume must be a positive number; got None"):
        build("storage", 1.0)
    with pytest.raises(ValueError, match="storage_initial_fraction must be in"):
        build("storage", 1.0, storage_volume=10.0, storage_initial_fraction=0.0)
    with pytest.raises(ValueError, match="so storage_volume, storage_initial_fraction does not"):
        build("batch", 1.0, storage_volume=10.0, storage_initial_fraction=0.2)
    with pytest.raises(ValueError, match="so storage_initial_concentrations does not apply"):
        build("continuous", None, storage_initial_concentrations=jnp.ones(2))
    assert build("continuous", None).output_ports == ["effluent"]
    storage = build("storage", 1.0, storage_volume=10.0)
    assert storage.output_ports == ["effluent", "overflow"]
    assert storage.state_names()[-3:] == ("storage.A", "storage.B", "storage.V")
    np.testing.assert_array_equal(np.asarray(storage.initial_state()[-3:]), [1.0, 0.0, 5.0])


@pytest.mark.parametrize("ctx", [None, FlowContext(state=None)])
def test_a_storage_feed_needs_its_state_for_the_overflow(sbr_model, ctx):
    """The overflow comes from the holding volume's level, so a storage-fed SBR
    asks for its state when the flow context has none; given it, the overflow
    is the holding volume's own rule."""
    sbr = SBRUnit("s", sbr_model, [SBRPhase("fill", 1.0, feed=True)], 100.0, 1.0, 1.0,
                  InterfaceSettling(1.0, 1.0), conditions={"T": 293.15}, feed="storage",
                  storage_volume=10.0)
    inflow = {"feed": jnp.asarray(3.0)}
    with pytest.raises(ValueError, match="unit 's' splits its flow by its own state"):
        sbr.flow_outputs(inflow, None, ctx)
    state = sbr.initial_state()
    flows = sbr.flow_outputs(inflow, None, FlowContext(state=state, t=jnp.asarray(0.5)))
    expected = sbr.storage_flows(0.5, state, inflow["feed"])["overflow"]
    assert float(flows["overflow"]) == float(expected)


@pytest.mark.parametrize("feed", ["batch", "continuous", "storage"])
def test_each_feed_mode_conserves_mass(feed_mode_run, feed):
    """What the influent brings in leaves through the decant (and overflow) or
    is held in the tank and the holding volume: the COD balance closes. The
    reaction conserves COD, so no gas term enters. The flow integrals are
    trapezoids over the 0.05 s saves, across steps at the phase boundaries, so
    the closure is set by the sampling (1e-3 to 2e-3 here, ten times smaller on
    a ten times finer grid); before the feed modes the discarded inflow left an
    imbalance of order one."""
    p, sol = feed_mode_run(feed)
    sol = _every(sol, 0.05)
    mb = p.mass_balance(sol, components=("COD",))
    assert mb["COD"].inflow == pytest.approx(100.0, rel=1e-9)   # 50 m3 of A = 1 per cycle
    assert abs(mb["COD"].relative_imbalance) < 3e-3


def test_a_continuous_feed_fills_the_tank_with_the_inflow_minus_the_decant(
    sbr_model, feed_mode_run
):
    """With feed='continuous' the volume follows V0 + Q_in t - decant_flow x
    (time spent decanting), whatever the phase (the fill pump does not apply)."""
    _, sol = feed_mode_run("continuous")
    t = np.asarray(sol.t)
    V = np.asarray(sol.state[:, sbr_model.n_species])
    expected = 50.0 + (50.0 / 27.0) * t - 10.0 * _fill_time(t, 20.0, 5.0, 27.0)
    # dV/dt is piecewise constant between located events: the solve (rtol 1e-8)
    # holds it to its tolerance.
    np.testing.assert_allclose(V, expected, rtol=1e-6)


def test_a_holding_volume_level_follows_the_inflow_minus_the_draw(
    make_small_sbr_plant, feed_mode_run
):
    """Started at 90 % (54 m3), the holding volume neither runs empty nor
    overflows: its level is 54 + Q_in t - feed_flow x (time spent filling), and
    the report says nothing overflowed and nothing was short."""
    from aquakin.plant import storage_report

    # The fraction sets only where the solve starts, so the start is put on the
    # shared storage-fed plant, whose solve is already compiled.
    y0 = make_small_sbr_plant("storage", storage_initial_fraction=0.9).initial_state()
    p, _ = feed_mode_run("storage")
    t = _FEED_GRID
    sol = _solve_on_feed_grid(p, y0=y0)
    report = storage_report(p, sol, "sbr")
    expected = 54.0 + (50.0 / 27.0) * t - 10.0 * _fill_time(t, 0.0, 5.0, 27.0)
    np.testing.assert_allclose(report.level, expected, rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(sol.unit_state("sbr")[:, -1]), report.level)
    assert report.overflow_volume == 0.0 and report.shortfall_volume == 0.0
    assert report.capacity == 60.0


def test_a_full_holding_volume_overflows_through_its_port(sbr_model, make_small_sbr_plant):
    """At 4 m3/s (108 m3 per cycle against a 50 m3 draw) the holding volume
    fills: its level never exceeds its capacity, the surplus leaves through the
    overflow port, and the mass balance closes with it as an outflow. The
    reported overflow volume equals what the volumes alone say overflowed: the
    inflow, less what the tank drew (its volume change plus the decant), less
    the holding volume's change."""
    from aquakin.plant import storage_report

    p = make_small_sbr_plant("storage", Q=4.0, storage_initial_fraction=0.9)
    t = np.linspace(0.0, 54.0, 1081)
    sol = p.solve(t_span=(0.0, 54.0), t_eval=jnp.asarray(t), rtol=1e-8, atol=1e-10)
    report = storage_report(p, sol, "sbr")
    # Full, to the solve's tolerance (rtol 1e-8): the overflow takes all the
    # surplus at the top of its band.
    assert report.level.max() == pytest.approx(60.0, rel=1e-6)
    overflow = p.stream(sol, "sbr.overflow")
    np.testing.assert_array_equal(np.asarray(overflow.Q), report.overflow)
    V = np.asarray(sol.unit_state("sbr")[:, sbr_model.n_species])
    drawn = V[-1] - V[0] + 10.0 * 10.0                    # two 5 s decants at 10 m3/s
    expected = 4.0 * 54.0 - drawn - (report.level[-1] - report.level[0])
    # The report integrates the overflow by trapezoids over the 0.05 s saves, and
    # the overflow steps by 4 m3/s where a fill starts and ends while full: each
    # step costs up to 0.1 m3 of the 110 m3, so 5e-3.
    assert report.overflow_volume == pytest.approx(expected, rel=5e-3)
    assert expected > 50.0
    mb = p.mass_balance(sol, components=("COD",))
    assert abs(mb["COD"].relative_imbalance) < 3e-3   # sampling, as in the test above
    assert "overflowed: 1" in report.summary()


def test_an_empty_holding_volume_limits_the_draw_and_reports_it(sbr_model, feed_mode_run):
    """Half full (30 m3) and fed 9.3 m3 during the 50 m3 fill, the holding
    volume runs empty: it stops at its pump's dead volume (1 % of 60 m3), the
    draw falls to the inflow, the tank fills short of full, and the shortfall
    reported over the cycle is what the tank did not receive."""
    from aquakin.plant import storage_report

    p, run = feed_mode_run("storage")
    sol = _every(run, 0.01, t_end=27.0)
    t = np.asarray(sol.t)
    report = storage_report(p, sol, "sbr")
    assert report.level.min() == pytest.approx(0.6, rel=1e-6)
    # By the end of the fill the draw has fallen to the inflow (the level decays
    # onto the dead volume at (10 - 1.85)/0.6 per second).
    end_of_fill = np.searchsorted(t, 4.99)
    assert report.draw[end_of_fill] == pytest.approx(50.0 / 27.0, rel=1e-6)
    assert report.shortfall[end_of_fill] == pytest.approx(10.0 - 50.0 / 27.0, rel=1e-6)
    V = np.asarray(sol.unit_state("sbr")[:, sbr_model.n_species])
    received = V[np.searchsorted(t, 5.0)] - 50.0
    assert received < 40.0
    # The shortfall jumps to zero when the fill ends, which the trapezoids over
    # the 0.01 s saves smear by about a half step (0.4 %).
    assert report.shortfall_volume == pytest.approx(50.0 - received, rel=1e-2)
    assert "ran empty: 11" in report.summary()


@pytest.mark.parametrize("saves", [3, 7, 541])
def test_the_holding_volumes_totals_do_not_depend_on_the_saves(make_small_sbr_plant, saves):
    """One 27 s cycle saved 3, 7 and 541 times. Half full and fed 50 m3, the
    volume runs empty in the 5 s fill: 30 m3 less its dead 0.6 m3, and the 5 s of
    inflow, reach the tank of the 50 m3 it asks for. Nearly full and fed 108 m3, it
    never runs short: what is not drawn (50 m3) or held (6 m3 more) overflows."""
    from aquakin.plant import storage_report

    t = jnp.linspace(0.0, 27.0, saves)
    for plant, overflow, shortfall in (
        (make_small_sbr_plant("storage"), 0.0, 50.0 - (30.0 - 0.6) - 5.0 * 50.0 / 27.0),
        (make_small_sbr_plant("storage", Q=4.0, storage_initial_fraction=0.9), 108.0 - 50.0 - 6.0, 0.0),
    ):
        sol = plant.solve(t_span=(0.0, 27.0), t_eval=t, rtol=1e-8, atol=1e-10)
        report = storage_report(plant, sol, "sbr")
        assert report.overflow_volume == pytest.approx(overflow, rel=1e-5)
        assert report.shortfall_volume == pytest.approx(shortfall, rel=1e-5)
        assert report.t.shape == report.level.shape == (saves,) and report.notes == ()


def test_a_waste_draw_counts_in_what_the_tank_received(make_small_sbr_plant):
    """1 m3/s wasted for the 2 s idle phase leaves the tank 2 m3 lower, not the
    holding volume 2 m3 short."""
    from aquakin.plant import SBRPhase, storage_report

    phases = [SBRPhase("fill", 5.0, feed=True), SBRPhase("react", 10.0, mixed=True), SBRPhase("settle", 5.0, settle=True),
              SBRPhase("decant", 5.0, decant=True), SBRPhase("idle", 2.0, waste=True)]
    plant = make_small_sbr_plant("storage", phases=phases, waste_flow=1.0)
    sol = plant.solve(t_span=(0.0, 27.0), t_eval=jnp.linspace(0.0, 27.0, 5), rtol=1e-8, atol=1e-10)
    report = storage_report(plant, sol, "sbr")
    assert report.shortfall_volume == pytest.approx(50.0 - (30.0 - 0.6) - 5.0 * 50.0 / 27.0, rel=1e-5)


def test_a_poorly_sampled_inflow_is_no_overflow_when_the_level_was_low(make_small_sbr_plant):
    """The inflow is at its peak at each of the three saves, so trapezoids over them
    double it; the volume is never near full, so nothing overflowed."""
    from aquakin.plant import storage_report

    plant = make_small_sbr_plant("storage", Q="1 + cos(2*pi*t/13.5)", storage_initial_fraction=0.1, feed_flow=2.0)
    coarse = plant.solve(t_span=(0.0, 27.0), t_eval=jnp.linspace(0.0, 27.0, 3), rtol=1e-8, atol=1e-10)
    report = storage_report(plant, coarse, "sbr")
    assert report.level.max() < 40.0 and report.overflow_volume == 0.0
    (note,) = report.notes
    assert note.startswith("overflow taken as zero") and note in report.summary()


def test_the_storage_report_refuses_an_sbr_without_a_holding_volume(make_small_sbr_plant):
    from aquakin.plant import storage_report

    p = make_small_sbr_plant("batch")
    with pytest.raises(ValueError, match="'sbr' is not an SBRUnit with feed='storage'"):
        storage_report(p, None, "sbr")


def test_grad_through_a_storage_fed_cycle_matches_finite_difference(
    sbr_model, make_small_sbr_plant
):
    """d(A + 2B at the end of a cycle)/dk through a storage-fed cycle -- the draw
    from the holding volume, its running empty, and the settle and decant --
    matches a central finite difference. (About 15 s, like the other small-SBR
    gradient tests: compiling the reverse pass through the stiff solve; it is
    the fast tier's only gradient through the holding volume.)"""
    p = make_small_sbr_plant("storage")
    base = p.default_parameters()
    a, b = sbr_model.species_index["A"], sbr_model.species_index["B"]

    def loss(k):
        sol = p.solve(t_span=(0.0, 27.0), t_eval=jnp.array([27.0]),
                      params=base.at[0].set(k), rtol=1e-10, atol=1e-12)
        return sol.state[-1, a] + 2.0 * sol.state[-1, b]

    k0 = float(base[0])
    h = 1e-4 * k0
    g = float(jax.grad(loss)(k0))
    fd = (float(loss(k0 + h)) - float(loss(k0 - h))) / (2.0 * h)
    # Central difference: O(h^2) ~ 1e-8 relative truncation, plus the solver's
    # 1e-10 tolerance over a 1e-4 step, ~1e-6.
    assert g == pytest.approx(fd, rel=1e-5)
    assert abs(g) > 1e-3


def _step_series(model, fill_Q):
    """A sampled fill-only feed over two cycles: ``fill_Q`` during each 5 s
    fill, stepping within 1e-9 s at the boundaries, and a spike of 1 m3/s at
    t = 11 s (inside a react phase) when ``fill_Q`` is negative."""
    spike = fill_Q < 0
    fill_Q = abs(fill_Q)
    eps = 1e-9
    t = [0.0, 5.0, 5.0 + eps, 27.0, 27.0 + eps, 32.0, 32.0 + eps, 54.0]
    Q = [fill_Q, fill_Q, 0.0, 0.0, fill_Q, fill_Q, 0.0, 0.0]
    if spike:
        t[3:3] = [10.5, 11.0, 11.5]
        Q[3:3] = [0.0, 1.0, 0.0]
    C = np.tile([1.0, 0.0], (len(t), 1))
    return InfluentSeries(t=jnp.asarray(t), Q=jnp.asarray(Q), C=jnp.asarray(C), model=model)


def test_a_batch_feed_is_checked_against_a_sampled_influent(sbr_model, make_small_sbr_plant):
    """A sampled feed that steps between 10 m3/s in the fill and nothing else
    passes; one that delivers 9 m3/s, or flows at one sample time inside a
    react phase, is refused, naming the time and the flow."""
    sbr = make_small_sbr_plant("batch").units["sbr"]
    sbr.check_inlet_flows({"feed": _step_series(sbr_model, 10.0)}, 0.0, 54.0)
    with pytest.raises(ValueError, match=r"delivers Q=9 at t=5e-06, in a fill phase, where "
                                         r"the schedule wants 10"):
        sbr.check_inlet_flows({"feed": _step_series(sbr_model, 9.0)}, 0.0, 54.0)
    with pytest.raises(ValueError, match=r"delivers Q=1 at t=11, in a phase that is not a fill"):
        sbr.check_inlet_flows({"feed": _step_series(sbr_model, -10.0)}, 0.0, 54.0)


def test_a_batch_feed_refuses_a_continuous_influent_and_its_advice_runs(
    sbr_model, make_small_sbr_plant, feed_mode_run
):
    """A continuous influent into a batch-fed SBR is refused before the solve;
    following the message (feed='continuous') solves, with the tank's volume
    after one cycle what the inflow less the decant says."""
    p = make_small_sbr_plant("batch", Q=50.0 / 27.0)
    with pytest.raises(ValueError, match=r"has feed='batch', but its inlet delivers Q=1\.85185 "
                                         r"at t=5e-06, in a fill phase.*use feed='continuous'"):
        p.solve(t_span=(0.0, 27.0))
    assert SMALL_SBR_CONTINUOUS_Q == 50.0 / 27.0  # the refused influent, fed continuously
    sol = _every(feed_mode_run("continuous")[1], 0.01, t_end=27.0)
    assert float(sol.state[-1, sbr_model.n_species]) == pytest.approx(50.0, rel=1e-6)


def test_a_batch_feed_from_another_unit_is_refused(sbr_model, make_small_sbr_plant):
    """Fed by another unit, a batch SBR's inlet flow is not known before the
    solve, so it cannot be checked and the solve is refused."""
    from aquakin.plant import MixerUnit, WiringError
    from aquakin.plant.influent import InfluentExpression

    p = Plant("fed", time_unit="s")
    p.add_unit(make_small_sbr_plant("batch").units["sbr"])
    p.add_unit(MixerUnit("mix", ["in"], sbr_model))
    p.add_influent("feed", InfluentExpression(sbr_model, Q=1.0, composition={"A": 1.0}),
                   to="mix.in")
    p.connect("mix.out", "sbr.feed")
    with pytest.raises(WiringError, match=r"needs an influent on 'feed'.*another unit feeds it"):
        p.solve(t_span=(0.0, 27.0))


def test_mass_balance_reads_sbr_inventory(asm1):
    """Regression for #348: mass_balance must read the SBR's [C, V, settling]
    inventory (volume at index n_species, settling state massless) rather than
    dropping the unit or misreading a state entry as the volume."""
    from aquakin import canonical_content
    from aquakin.plant.balance import _unit_inventory
    sbr = _sbr(asm1)
    p = _plant(asm1, sbr)
    p._build_state_layout()
    p._build_parameter_layout()
    params = p.default_parameters()
    n = asm1.n_species
    C = asm1.default_concentrations()
    state = jnp.concatenate([C, jnp.array([700.0]), jnp.array([0.9, 0.1])])  # V=700, clarity 0.9
    content = {q: canonical_content(asm1, q, electron_acceptor_cod=False, params=params)
               for q in ("COD", "N", "P")}
    inv = _unit_inventory(p, "sbr", state, {asm1.name: content}, params)
    for q in ("COD", "N", "P"):
        expected = 700.0 * float(np.dot(np.asarray(C), np.asarray(content[q])))
        assert inv[q] == pytest.approx(expected, rel=1e-9, abs=0)
    assert inv["COD"] > 0.0                                   # unit is not dropped
    # the dimensionless settling state carries no mass
    inv2 = _unit_inventory(p, "sbr", state.at[n + 1].set(0.1),
                           {asm1.name: content}, params)
    assert inv2["COD"] == pytest.approx(inv["COD"], rel=1e-12)


def test_mass_balance_closes_over_aerobic_anoxic_decant_cycles(asm1):
    """Regression for #852: plant.mass_balance must integrate an SBR's reaction
    and aeration terms, so its COD and N balances close.

    A full tank is never fed; each 0.4 d cycle is aerobic, anoxic, settle and
    decant, so the oxygen transferred in the aerobic phase (COD), the nitrate
    denitrified to N₂ in the anoxic phase (N) and the decanted effluent are the
    only exits, and the volume falls 1000 -> 750 -> 500 m³ over the two
    cycles. Before the fix the SBR took no part in the gas term, so the gas was
    0 and the relative imbalance was 7.4 (COD) and 3.1 (N).

    The gas integrals are trapezoids over the saves, so the closure is set by
    the sampling: on this 321-point grid it is 5.1e-3 (COD) and 2.1e-3 (N),
    against 5.0e-3 and 1.1e-2 for a constantly aerated CSTR of the same
    kinetics and start, and both fall below 3e-4 on 1601 points.
    """
    idx = asm1.species_index
    C0 = np.asarray(asm1.default_concentrations()).copy()
    for sp, v in dict(SS=50.0, SNH=30.0, SNO=20.0, XS=100.0, XB_H=1000.0,
                      XB_A=100.0, SO=2.0, SALK=7.0).items():
        C0[idx[sp]] = v
    phases = [SBRPhase("aerobic", 0.15, kla=120.0),
              SBRPhase("anoxic", 0.15, mixed=True),
              SBRPhase("settle", 0.05, settle=True),
              SBRPhase("decant", 0.05, decant=True)]
    sbr = SBRUnit("sbr", asm1, phases, full_volume=1000.0, feed_flow=None,
                  decant_flow=5000.0,
                  settling=InterfaceSettling(v_settle=400.0, area=200.0),
                  particulate_species=_PARTS, initial_fraction=1.0,
                  conditions={"T": 293.15}, initial_concentrations=jnp.asarray(C0),
                  feed="continuous")
    p = Plant("sbr_batch", time_unit="d")
    p.add_unit(sbr)
    p.add_influent("feed", InfluentSeries.constant(asm1, Q=0.0), to="sbr.feed")
    sol = p.solve(t_span=(0.0, 0.8), t_eval=jnp.linspace(0.0, 0.8, 321))
    V = np.asarray(sol.state[:, asm1.n_species])
    assert V[-1] == pytest.approx(500.0, rel=1e-4)   # the volume did vary

    mb = p.mass_balance(sol)
    assert mb["COD"].inflow == 0.0 and mb["N"].inflow == 0.0
    assert mb.gas_detail["aeration_O2"] > 0.0
    assert mb.gas_detail["denitrification_N2"] > 0.0
    # Tolerance from the sampling (see the docstring): the CSTR reference on the
    # same grid closes to 1.1e-2 in N.
    assert abs(mb["COD"].relative_imbalance) < 1e-2
    assert abs(mb["N"].relative_imbalance) < 1e-2


def test_oxygen_transfer_follows_the_phase_rhs_is_in(asm1):
    """The SBR's mass-balance aeration term is the rhs aeration term: kLa of the
    active phase times (do_sat - SO), and zero in an unaerated phase."""
    sbr = _sbr(asm1)                                  # react (0.1-0.4) aerated
    state = sbr.initial_state()
    o2 = asm1.species_index["SO"]
    so = float(state[o2])
    oxygen, stripped = sbr.oxygen_transfer(0.2, state, {}, None, None)
    assert float(oxygen[o2]) == pytest.approx(240.0 * (sbr.do_sat - so), rel=1e-12)
    assert float(jnp.sum(jnp.abs(oxygen))) == pytest.approx(abs(float(oxygen[o2])), rel=1e-12)
    assert float(jnp.max(jnp.abs(stripped))) == 0.0
    # The fill phase (0-0.1) and the next cycle's settle (0.65+0.45) are unaerated.
    assert float(jnp.max(jnp.abs(sbr.oxygen_transfer(0.05, state, {}, None, None)[0]))) == 0.0
    assert float(jnp.max(jnp.abs(sbr.oxygen_transfer(1.1, state, {}, None, None)[0]))) == 0.0
    assert sbr.required_signals == ()
    # The reaction volume is the state's liquid volume, not the full volume.
    assert np.all(sbr.reaction_volumes(state, asm1.default_parameters()) == 500.0)


@pytest.mark.slow
def test_grad_through_a_cycle_matches_finite_difference(asm1):
    """d(sum of squared end-of-cycle states)/d(parameter scale) through one ASM1
    SBR cycle matches a central finite difference."""
    sbr = _sbr(asm1)
    p = _plant(asm1, sbr)
    base = p.default_parameters()

    def loss(scale):
        sol = p.solve(t_span=(0.0, 0.65), t_eval=jnp.array([0.65]),
                      params=base * scale, rtol=1e-10, atol=1e-8)
        return jnp.sum(sol.state ** 2)

    g = float(jax.grad(loss)(1.0))
    h = 3e-4
    fd = (float(loss(1.0 + h)) - float(loss(1.0 - h))) / (2.0 * h)
    assert np.isfinite(g)
    # The tight tolerances keep the solve's error out of the difference
    # quotient: at these the central difference agrees with itself to ~1e-6
    # for h from 1e-4 to 3e-4, while at the default tolerances (the
    # auto-scaled atol) it moves by ~1e-3. At h = 1e-3 the scale on the SBR's
    # temperature (0.3 K) already costs ~2e-5 of truncation.
    assert g == pytest.approx(fd, rel=1e-5)


# --- settling models (unit level) -------------------------------------------

def test_interface_settling_clarifies_particulates_only(asm1):
    m = InterfaceSettling(v_settle=400.0, area=200.0)
    m.bind(asm1, _PARTS)
    C = asm1.default_concentrations()
    # fully clarified (c=1): particulates -> 0, solubles unchanged
    mult = m.decant_multiplier(C, jnp.asarray(1000.0), jnp.asarray([1.0, 0.0]))
    assert float(mult[asm1.species_index["XB_H"]]) == pytest.approx(0.0, abs=0)
    assert float(mult[asm1.species_index["SS"]]) == pytest.approx(1.0)
    # mixed (c=0): no clarification
    mult0 = m.decant_multiplier(C, jnp.asarray(1000.0), jnp.asarray([0.0, 1.0]))
    assert float(mult0[asm1.species_index["XB_H"]]) == pytest.approx(1.0)


def test_interface_settling_grows_settles_mixes_and_holds(asm1):
    m = InterfaceSettling(v_settle=400.0, area=200.0)
    m.bind(asm1, _PARTS)
    C = asm1.default_concentrations()
    V = jnp.asarray(1000.0)
    settling, mixing, quiescent = jnp.asarray(1.0), jnp.asarray(1.0), jnp.asarray(0.0)
    # settling active (not mixed) -> clarity rises
    dc_settle = m.extra_rhs(C, V, jnp.asarray([0.0, 1.0]), settling, quiescent)
    # actively mixed (not settling) -> clarity relaxes toward 0
    dc_mix = m.extra_rhs(C, V, jnp.asarray([0.5, 0.5]), quiescent, mixing)
    # quiescent (neither: decant/idle) -> clarity held, so the decant stays clear
    dc_hold = m.extra_rhs(C, V, jnp.asarray([0.5, 0.5]), quiescent, quiescent)
    assert float(dc_settle[0]) > 0.0
    assert float(dc_mix[0]) < 0.0
    assert float(dc_hold[0]) == pytest.approx(0.0, abs=0)


def test_the_interface_descends_at_the_settling_velocity(asm1):
    """600 m3 over 200 m2 is 3 m deep, so an interface falling at 30 m/d
    clarifies a tenth of the tank per 0.01 d: at a quarter clarified the zone
    grows by 10 (1 - 0.25) = 7.5 /d and its ratio falls as fast. Stirred at
    40 /d, both relax to the mixed tank; left quiet, nothing moves."""
    settling = InterfaceSettling(v_settle=30.0, area=200.0, remix_rate=40.0)
    settling.bind(asm1, ["XB_H"])
    np.testing.assert_array_equal(settling.initial_extra_state(), [0.0, 1.0])
    rate = lambda settle, mix: np.asarray(
        settling.extra_rhs(None, jnp.asarray(600.0), jnp.asarray([0.25, 0.8]), settle, mix)
    )
    np.testing.assert_allclose(rate(1.0, 0.0), [7.5, -7.5], rtol=1e-12)
    np.testing.assert_allclose(rate(0.0, 1.0), [-10.0, 8.0], rtol=1e-12)
    np.testing.assert_array_equal(rate(0.0, 0.0), [0.0, 0.0])


def test_each_layer_empties_into_the_next_at_the_settling_velocity(asm1):
    """Four layers of a tank 3 m deep are 0.75 m each, so solids falling at
    30 m/d leave a layer at 40 /d of what it holds, and the bottom one keeps
    what it gets. Stirred at 40 /d, each layer goes to the mean of 1. The
    decant takes the top layer's solids and the waste the bottom one's; the
    solubles leave at the bulk concentration."""
    settling = LayeredSettling(n_layers=4, v_settle=30.0, area=200.0, remix_rate=40.0)
    settling.bind(asm1, ["XB_H"])
    r = jnp.asarray([0.4, 0.8, 1.2, 1.6])
    V = jnp.asarray(600.0)
    rate = lambda settle, mix: np.asarray(settling.extra_rhs(None, V, r, settle, mix))
    np.testing.assert_allclose(rate(1.0, 0.0), [-16.0, -16.0, -16.0, 48.0], rtol=1e-12)
    np.testing.assert_allclose(rate(0.0, 1.0), [24.0, 8.0, -8.0, -24.0], rtol=1e-12)
    np.testing.assert_array_equal(rate(0.0, 0.0), np.zeros(4))
    for multiplier, solids in ((settling.decant_multiplier, 0.4), (settling.waste_multiplier, 1.6)):
        expected = np.ones(asm1.n_species)
        expected[asm1.species_index["XB_H"]] = solids
        np.testing.assert_allclose(multiplier(None, V, r), expected, rtol=1e-12)


def test_the_draws_move_the_layers_solids_as_their_mass_balance_says(asm1):
    """A decant of 60 m3/d and a waste of 20 off a 600 m3 tank of four equal
    layers. Each layer's solids change by what crosses its faces, which the
    decant lifts past them and the waste draws down; a layer's ratio to the
    bulk is then its share of what is left."""
    settling = LayeredSettling(n_layers=4, v_settle=30.0, area=200.0)
    settling.bind(asm1, ["XB_H"])
    r, V, decant, waste = np.array([0.4, 0.8, 1.2, 1.6]), 600.0, 60.0, 20.0
    # Upward flow through each face relative to the shrinking layers, top to
    # bottom: +60 (the decant), 40, 20, 0, -20 (the waste).
    up = np.array([60.0, 40.0, 20.0, 0.0, -20.0])
    carried = up * np.array([r[0], r[1], r[2], r[3], r[3]])  # by the layer it comes from
    mass, change = V / 4.0 * r, carried[1:] - carried[:-1]
    total, lost = mass.sum(), change.sum()
    assert lost == pytest.approx(-60.0 * 0.4 - 20.0 * 1.6, rel=1e-12)
    expected = 4.0 * change / total - 4.0 * mass * lost / total**2
    got = settling.draw_rhs(None, jnp.asarray(V), jnp.asarray(r), jnp.asarray(decant), jnp.asarray(waste))
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-15)


def test_layered_settling_average_ratio_conserved(asm1):
    """Settling redistributes the particulate profile downward but conserves its
    cross-layer average (mass moves between layers, none leaves the profile)."""
    m = LayeredSettling(n_layers=5, v_settle=400.0, area=200.0)
    m.bind(asm1, _PARTS)
    C = asm1.default_concentrations()
    dr = m.extra_rhs(C, jnp.asarray(1000.0), jnp.ones((5,)),
                     jnp.asarray(1.0), jnp.asarray(0.0))   # settling, not mixed
    assert float(jnp.sum(dr)) == pytest.approx(0.0, abs=1e-9)   # mean ratio held
    assert float(dr[0]) < 0.0 and float(dr[-1]) > 0.0           # top down, bottom up
    # a quiescent (decant) call holds the profile -- no redistribution, no remix
    dr_hold = m.extra_rhs(C, jnp.asarray(1000.0),
                          jnp.asarray([0.2, 0.6, 1.0, 1.4, 1.8]),
                          jnp.asarray(0.0), jnp.asarray(0.0))
    assert float(jnp.max(jnp.abs(dr_hold))) == pytest.approx(0.0, abs=0)


# --- sludge wasting ----------------------------------------------------------

def _waste_phases():
    """The small SBR's cycle with the last 0.5 s of the decant given to a waste
    draw: 45 m3 decanted and 5 m3 wasted at 10 m3/s, so the tank still returns
    to its 50 m3 heel each 27 s cycle."""
    return [
        SBRPhase("fill", 5.0, feed=True),
        SBRPhase("react", 10.0, mixed=True),
        SBRPhase("settle", 5.0, settle=True),
        SBRPhase("decant", 4.5, decant=True),
        SBRPhase("waste", 0.5, waste=True),
        SBRPhase("idle", 2.0),
    ]


@pytest.fixture(scope="module")
def waste_runs(make_small_sbr_plant):
    """The small SBR over three cycles with and without the waste phase, on a
    0.05 s grid: ``{"wasted" | "unwasted": (plant, solution)}``."""
    t = jnp.linspace(0.0, 81.0, 1621)
    unwasted = [SBRPhase(p.name, p.duration, feed=p.feed, decant=p.decant or p.waste,
                         settle=p.settle, mixed=p.mixed) for p in _waste_phases()]
    plants = {
        "wasted": make_small_sbr_plant(phases=_waste_phases(), waste_flow=10.0),
        "unwasted": make_small_sbr_plant(phases=unwasted),
    }
    return {k: (p, p.solve(t_span=(0.0, 81.0), t_eval=t, rtol=1e-8, atol=1e-10))
            for k, p in plants.items()}


def test_a_waste_phase_draws_thickened_sludge_through_its_port(sbr_model, waste_runs):
    """The waste port carries ``waste_flow`` in the waste phase only, at the
    blanket concentration: the particulate B at the capped-blanket ratio of the
    zones the settle and the decant left, the soluble A at the bulk. The tank
    returns to its heel each cycle. The 45 m3 decant draws off most of the
    clarified zone first, so the blanket is a smaller multiple of the bulk it
    leaves (1.17 to 1.20; 1.2 to 1.3 before #1593, read against the bulk before
    the decant)."""
    p, sol = waste_runs["wasted"]
    sbr = p.units["sbr"]
    assert sbr.output_ports == ["effluent", "waste"]
    n = sbr_model.n_species
    a, b = sbr_model.species_index["A"], sbr_model.species_index["B"]
    waste = p.stream(sol, "sbr.waste")
    Q = np.asarray(waste.Q)
    on = np.where(Q > 0.0)[0]
    t = np.asarray(sol.t)
    tau = np.mod(t[on], 27.0)
    assert on.size >= 18 and np.all((tau >= 24.5 - 1e-9) & (tau <= 25.0 + 1e-9))
    np.testing.assert_allclose(Q[on], 10.0, rtol=1e-12)
    C = np.asarray(sol.state)
    c, r = np.clip(C[on, n + 1], 0.0, 1.0), C[on, n + 2]
    ratio = np.minimum((1.0 - c * r) / (1.0 - c), 3.0)
    assert np.all(ratio > 1.15)                      # the settle thickened the blanket
    np.testing.assert_allclose(np.asarray(waste.C)[on, b], ratio * C[on, b], rtol=1e-12)
    np.testing.assert_allclose(np.asarray(waste.C)[on, a], C[on, a], rtol=1e-12)
    V = C[:, n]
    for end in (27.0, 54.0, 81.0):
        assert V[np.argmin(np.abs(t - end))] == pytest.approx(50.0, rel=1e-6)


def test_a_waste_phase_conserves_mass_and_removes_solids(waste_runs):
    """With the waste phase the COD balance closes (the waste port is a plant
    outlet), and the tank ends each run holding less B than the same cycle
    decanting that 5 m3 instead: the thickened waste takes out solids the
    clarified decant would have left behind."""
    held = {}
    for key, (p, sol) in waste_runs.items():
        mb = p.mass_balance(sol, components=("COD",))
        assert mb["COD"].inflow == pytest.approx(150.0, rel=1e-9)
        assert abs(mb["COD"].relative_imbalance) < 3e-3
        b = p.units["sbr"].model.species_index["B"]
        held[key] = float(sol.state[-1, b])
    wasted = waste_runs["wasted"][0]
    assert "sbr.waste" in wasted.mass_balance(waste_runs["wasted"][1]).effluent_ports
    assert held["wasted"] < 0.9 * held["unwasted"]


def test_grad_through_a_waste_draw_matches_finite_difference(sbr_model, make_small_sbr_plant):
    """d(B held after the settle, decant and waste)/d(waste_flow) matches a
    central finite difference: the waste flow is a plant parameter the solve
    differentiates through."""
    p = make_small_sbr_plant(phases=_waste_phases(), waste_flow=10.0)
    base = p.default_parameters()
    slot = p.parameter_index("sbr.waste_flow")
    b = sbr_model.species_index["B"]
    sbr = p.units["sbr"]
    full = sbr.initial_state().at[sbr_model.n_species].set(sbr.full_volume)
    y0 = p.initial_state(overrides={"sbr": full})

    def held(q):
        sol = p.solve(t_span=(15.0, 26.0), t_eval=jnp.array([26.0]),
                      params=base.at[slot].set(q), y0=y0, rtol=1e-10, atol=1e-12)
        V = sol.state[-1, sbr_model.n_species]
        return V * sol.state[-1, b]

    g = float(jax.grad(held)(10.0))
    h = 1e-3
    fd = (float(held(10.0 + h)) - float(held(10.0 - h))) / (2.0 * h)
    assert g == pytest.approx(fd, rel=1e-5)
    assert g < 0.0                                   # wasting faster holds less B


def test_waste_flow_needs_a_waste_phase_and_a_waste_phase_needs_it(sbr_model, make_small_sbr_plant):
    with pytest.raises(ValueError, match="no waste phase, so waste_flow does not apply"):
        make_small_sbr_plant(waste_flow=10.0)
    with pytest.raises(ValueError, match="waste_flow must be a positive number; got None"):
        make_small_sbr_plant(phases=_waste_phases())
    with pytest.raises(ValueError, match=r"waste_flow must be a positive number; got 0\.0"):
        make_small_sbr_plant(phases=_waste_phases(), waste_flow=0.0)


def test_an_sbr_without_a_waste_phase_has_no_waste_port_or_parameter(make_small_sbr_plant):
    p = make_small_sbr_plant()
    assert p.units["sbr"].output_ports == ["effluent"]
    assert "sbr.waste_flow" not in p.parameter_names()
    wasted = make_small_sbr_plant(phases=_waste_phases(), waste_flow=10.0)
    assert "sbr.waste_flow" in wasted.parameter_names()


def test_interface_settling_wastes_the_capped_blanket(asm1):
    """The waste draw is the bulk when mixed, the blanket the clarified zone
    leaves below it -- so a clarified-zone share c of the decant multiplier and
    (1 - c) of the waste multiplier add back to the bulk -- and the cap once the
    blanket would thicken past ``max_thickening``. Solubles stay at the bulk."""
    m = InterfaceSettling(v_settle=400.0, area=200.0, max_thickening=2.0)
    m.bind(asm1, _PARTS)
    C = asm1.default_concentrations()
    V = jnp.asarray(1000.0)
    x, s = asm1.species_index["XB_H"], asm1.species_index["SS"]
    for c in (0.0, 0.3, 0.5):
        extra = jnp.asarray([c, 1.0 - c])
        w = float(m.waste_multiplier(C, V, extra)[x])
        d = float(m.decant_multiplier(C, V, extra)[x])
        assert w == pytest.approx((1.0 - c + c**2) / (1.0 - c), rel=1e-12)
        assert c * d + (1.0 - c) * w == pytest.approx(1.0, rel=1e-12)
    assert float(m.waste_multiplier(C, V, jnp.asarray([0.0, 1.0]))[x]) == 1.0
    for c in (0.8, 1.0):                              # past the cap, fully clarified included
        mult = m.waste_multiplier(C, V, jnp.asarray([c, 1.0 - c]))
        assert float(mult[x]) == 2.0 and float(mult[s]) == 1.0
    grad = jax.grad(lambda c: m.waste_multiplier(C, V, jnp.stack([c, 1.0 - c]))[x])(1.0)
    assert float(grad) == 0.0                         # the cap holds a finite gradient


def _draw_plant(sbr_model, settling):
    """A 100 m3 SBR of B alone (no A, so nothing reacts and the feed is
    negligible) that settles for 5 s, decants 75 m3 at 10 m3/s over t = 5..12.5 s,
    then wastes 10 m3 at 10 m3/s."""
    phases = [SBRPhase("settle", 5.0, settle=True), SBRPhase("decant", 7.5, decant=True),
              SBRPhase("waste", 1.0, waste=True), SBRPhase("idle", 1.0)]
    sbr = SBRUnit("sbr", sbr_model, phases, full_volume=100.0, feed_flow=None,
                  decant_flow=10.0, waste_flow=10.0, settling=settling,
                  particulate_species=["B"], initial_fraction=1.0,
                  conditions={"T": 293.15}, feed="continuous")
    p = Plant("draws", time_unit="s")
    p.add_unit(sbr)
    p.add_influent("feed", InfluentExpression(sbr_model, Q=1e-12, composition={"A": 0.0}),
                   to="sbr.feed")
    return p


def _draw_run(sbr_model, settling, settled=None):
    """The settling state, B held (g) and the waste concentration over the
    bulk's at t = 5 (settled), 12.5 (decanted) and 13.5 (wasted), from a tank
    of 1000 g/m3 B: settled from mixed over t = 0..5, or put in the settled
    state ``settled`` at t = 5."""
    p = _draw_plant(sbr_model, settling)
    n = sbr_model.n_species
    b = sbr_model.species_index["B"]
    s0 = p.units["sbr"].initial_state().at[:n].set(0.0).at[b].set(1000.0)
    t0 = 0.0
    if settled is not None:
        s0, t0 = s0.at[n + 1:].set(jnp.asarray(settled)), 5.0
    sol = p.solve(t_span=(t0, 13.5), t_eval=jnp.asarray([5.0, 12.5, 13.5]),
                  y0=p.initial_state(overrides={"sbr": s0}), rtol=1e-10, atol=1e-10)
    S = np.asarray(sol.state)
    held = S[:, n] * S[:, b]
    waste = np.asarray(p.stream(sol, "sbr.waste").C)[:, b] / S[:, b]
    return S[:, n + 1:], held, waste


def test_a_decant_of_the_clarified_zone_leaves_a_blanket_wasted_from_it(sbr_model):
    """Regression for #1593: 100 kg of B settles from mixed for 5 s to clarity
    ``c = 1 - exp(-v t / depth) = 1 - exp(-1.6)``, the clarified 79.8 m3 at
    ``1 - c`` of the 1000 g/m3 and the 20.2 m3 blanket below it at
    ``(1 - c + c**2) / (1 - c)`` of it. Decanting 75 m3 of the clarified zone
    removes ``75 (1 - c)`` kg; the waste then draws 10 m3 of the unchanged
    blanket. Before the fix the decant took 24.4 kg against 15.1 kg: each draw
    re-clarified against the bulk it had already enriched."""
    zones, held, waste = _draw_run(
        sbr_model, InterfaceSettling(v_settle=3.2, area=10.0, max_thickening=10.0))
    c = 1.0 - np.exp(-3.2 * 5.0 / 10.0)
    assert zones[0, 0] == pytest.approx(c, rel=1e-8)
    blanket = 1000.0 * (1.0 - c + c**2) / (1.0 - c)
    assert held[0] - held[1] == pytest.approx(75.0 * (1.0 - c) * 1000.0, rel=1e-6)
    assert held[1] - held[2] == pytest.approx(10.0 * blanket, rel=1e-6)
    # At the end of the waste the tank holds 15 m3 (the clarified liquid the
    # decant left and the rest of the blanket), and the waste is the blanket.
    assert waste[2] == pytest.approx(blanket / (held[2] / 15.0), rel=1e-6)


def test_a_decant_of_exactly_the_clarified_zone_leaves_only_blanket(sbr_model):
    """Regression for #1593, the issue's case: a tank settled from mixed to
    clarity 0.75 (the clarified 75 % at 0.25 of the bulk) holding 100 kg of B.
    Decanting exactly the clarified 75 m3 removes what that zone held,
    0.75 * 0.25 * 100 kg, and leaves only blanket, so the waste leaves at the
    bulk. Before the fix the decant took 29.3 kg and the waste left at 3x the
    bulk."""
    _, held, waste = _draw_run(sbr_model, InterfaceSettling(v_settle=2.0, area=10.0),
                               settled=[0.75, 0.25])
    assert held[0] == pytest.approx(1.0e5, rel=1e-12)
    assert held[0] - held[1] == pytest.approx(0.75 * 0.25 * 1.0e5, rel=1e-6)
    assert waste[2] == pytest.approx(1.0, rel=1e-6)
    assert held[1] - held[2] == pytest.approx(10.0 / 25.0 * held[1], rel=1e-6)


def test_a_decant_past_the_clear_top_layer_reaches_the_solids_below(sbr_model):
    """Regression for #1593: four layers, the top one clear and the solids in
    the three below at 4/3 of the bulk. Decanting 75 m3 of the 100 m3 tank
    takes the clear 25 m3 and then 50 m3 at 4/3 * 1000 g/m3, 66.7 kg, and
    leaves 25 m3 at the remaining layers' 4/3 of the old bulk, which is the new
    bulk: the waste leaves at it. Before the fix the decant drew the top layer's
    ratio of 0 throughout (it removed nothing) and the waste left at 4/3 of the
    bulk. The upwind transport between the layers smears the profile by one
    layer's width, so the decant is within 0.5 % of the exact draw and the waste
    within 1 % of the bulk."""
    _, held, waste = _draw_run(sbr_model, LayeredSettling(n_layers=4, v_settle=2.0, area=10.0),
                               settled=[0.0, 4.0 / 3.0, 4.0 / 3.0, 4.0 / 3.0])
    assert held[0] - held[1] == pytest.approx(50.0 * 4.0 / 3.0 * 1000.0, rel=5e-3)
    assert waste[2] == pytest.approx(1.0, rel=1e-2)


def test_interface_settling_from_mixed_holds_its_zones_consistent(asm1):
    """Settling from mixed and remixing keep the clarified zone at ``1 - c`` of
    the bulk (``r = 1 - c``), so the blanket holds the rest; the draw term
    shrinks the clarified zone by the decant and the blanket by the waste."""
    m = InterfaceSettling(v_settle=400.0, area=200.0)
    m.bind(asm1, _PARTS)
    C = asm1.default_concentrations()
    V = jnp.asarray(1000.0)
    one, zero = jnp.asarray(1.0), jnp.asarray(0.0)
    for c in (0.0, 0.3, 0.7):
        for flags in ((one, zero), (zero, one)):
            dc, dr = m.extra_rhs(C, V, jnp.asarray([c, 1.0 - c]), *flags)
            assert float(dr) == pytest.approx(-float(dc), rel=1e-12, abs=0)
    # Decant 10 m3/d off a 1000 m3 tank at c = 0.5, r = 0.5: the clarified
    # volume falls at 10 while V does, so c falls at 10 * (1 - c) / V; the bulk
    # rises by 10 * (1 - r) / V of itself and r falls by r times that.
    dc, dr = m.draw_rhs(C, V, jnp.asarray([0.5, 0.5]), jnp.asarray(10.0), zero)
    assert float(dc) == pytest.approx(-10.0 * 0.5 / 1000.0, rel=1e-12)
    assert float(dr) == pytest.approx(-0.5 * 10.0 * 0.5 / 1000.0, rel=1e-12)
    # Waste 10 m3/d: the blanket (at (1 - 0.25) / 0.5 = 1.5) shrinks, c rises.
    dc, dr = m.draw_rhs(C, V, jnp.asarray([0.5, 0.5]), zero, jnp.asarray(10.0))
    assert float(dc) == pytest.approx(10.0 * 0.5 / 1000.0, rel=1e-12)
    assert float(dr) == pytest.approx(-0.5 * 10.0 * (1.0 - 1.5) / 1000.0, rel=1e-12)
    # A zone drawn down to nothing moves no more, and the decant then draws the bulk.
    spent = jnp.asarray([0.0, 0.3])
    assert np.all(np.asarray(m.draw_rhs(C, V, spent, jnp.asarray(10.0), zero)) == 0.0)
    assert float(m.decant_multiplier(C, V, spent)[asm1.species_index["XB_H"]]) == 1.0


def test_layered_draws_keep_the_mean_ratio_and_a_uniform_profile(asm1):
    """The draw transport conserves the profile's mean ratio of 1 and leaves a
    uniform (mixed) profile uniform, for a decant, a waste and both at once."""
    m = LayeredSettling(n_layers=5, v_settle=400.0, area=200.0)
    m.bind(asm1, _PARTS)
    C = asm1.default_concentrations()
    V = jnp.asarray(1000.0)
    profile = jnp.asarray([0.1, 0.4, 1.0, 1.5, 2.0])
    for q_d, q_w in ((10.0, 0.0), (0.0, 10.0), (7.0, 3.0)):
        q_d, q_w = jnp.asarray(q_d), jnp.asarray(q_w)
        dr = m.draw_rhs(C, V, profile, q_d, q_w)
        assert float(jnp.sum(dr)) == pytest.approx(0.0, abs=1e-15)
        flat = m.draw_rhs(C, V, jnp.ones((5,)), q_d, q_w)
        np.testing.assert_allclose(np.asarray(flat), 0.0, atol=1e-17)
    # A decant drains the clear top layer toward the layer below it.
    assert float(m.draw_rhs(C, V, profile, jnp.asarray(10.0), jnp.asarray(0.0))[0]) > 0.0


def test_a_custom_settling_model_needs_no_draw_term_of_its_own(sbr_model, make_small_sbr_plant):
    """A ``SettlingModel`` whose state does not depend on the bulk inherits a
    draw term of no change: a stateless model that always decants B at half the
    bulk runs in an SBR, and over a decant-only span (nothing fed or reacting)
    the tank loses B at half the rate it loses volume, ``M ∝ V**0.5``."""
    from aquakin.plant.settling import SettlingModel

    class _HalfClear(SettlingModel):
        def extra_state_size(self):
            return 0

        def initial_extra_state(self):
            return jnp.zeros((0,))

        def extra_state_names(self):
            return ()

        def extra_rhs(self, C, V, extra, settling_active, mixing_active):
            return jnp.zeros((0,))

        def decant_multiplier(self, C, V, extra):
            return 1.0 - 0.5 * self._particulate_mask

        def waste_multiplier(self, C, V, extra):
            return jnp.ones_like(C)

    model = _HalfClear()
    assert model.draw_rhs(None, 1.0, jnp.zeros((0,)), 1.0, 1.0).shape == (0,)
    phases = [SBRPhase("decant", 5.0, decant=True), SBRPhase("idle", 1.0)]
    p = make_small_sbr_plant("continuous", Q=1e-12, phases=phases, settling=model,
                             initial_fraction=1.0)
    n, b = sbr_model.n_species, sbr_model.species_index["B"]
    s0 = p.units["sbr"].initial_state().at[:n].set(0.0).at[b].set(100.0)
    sol = p.solve(t_span=(0.0, 5.0), t_eval=jnp.asarray([0.0, 5.0]),
                  y0=p.initial_state(overrides={"sbr": s0}), rtol=1e-10, atol=1e-10)
    S = np.asarray(sol.state)
    assert S[-1, n] == pytest.approx(50.0, rel=1e-9)
    assert S[-1, n] * S[-1, b] == pytest.approx(100.0 * 100.0 * 0.5**0.5, rel=1e-6)


def test_interface_settling_refuses_a_thickening_below_one():
    with pytest.raises(ValueError, match="max_thickening must be >= 1"):
        InterfaceSettling(v_settle=1.0, area=1.0, max_thickening=0.5)


def test_layered_settling_wastes_the_bottom_layer(asm1):
    m = LayeredSettling(n_layers=3, v_settle=400.0, area=200.0)
    m.bind(asm1, _PARTS)
    C = asm1.default_concentrations()
    mult = m.waste_multiplier(C, jnp.asarray(1000.0), jnp.asarray([0.2, 1.0, 1.8]))
    assert float(mult[asm1.species_index["XB_H"]]) == pytest.approx(1.8, rel=1e-12)
    assert float(mult[asm1.species_index["SS"]]) == 1.0


def test_a_wasting_sbr_round_trips_through_its_spec(make_small_sbr_plant):
    """The waste phase, ``waste_flow``, the waste port and ``max_thickening``
    are written to the spec and read back to the same plant."""
    from aquakin.plant.spec import spec_fingerprint

    p = make_small_sbr_plant(phases=_waste_phases(), waste_flow=10.0, waste_port="was",
                             settling=InterfaceSettling(v_settle=2.0, area=10.0,
                                                        remix_rate=1.0, max_thickening=2.5))
    spec = p.to_spec()
    unit = spec["units"]["sbr"]
    assert unit["waste_flow"] == 10.0 and unit["waste_port"] == "was"
    assert [ph["waste"] for ph in unit["phases"]] == [False] * 4 + [True, False]
    assert unit["settling"]["max_thickening"] == 2.5
    back = Plant.from_spec(spec)
    sbr = back.units["sbr"]
    assert sbr.output_ports == ["effluent", "was"] and sbr.settling.max_thickening == 2.5
    assert spec_fingerprint(back.to_spec()) == spec_fingerprint(spec)


# --- the volume budget (#1334) ----------------------------------------------

def test_a_batch_schedule_that_overfills_the_tank_is_refused_before_the_solve(
    sbr_model, make_small_sbr_plant
):
    """``full_volume`` was never a bound: a cycle filling 50 m3 more than it
    decants took the 100 m3 tank to 150 m3 with no warning. The first fill
    (50 m3 heel + 50 m3) reaches the brim and is accepted; decanting only
    40 m3 of it leaves the second fill 10 m3 over."""
    p = make_small_sbr_plant("batch", decant_flow=8.0)
    with pytest.raises(ValueError, match=r"overfills: its 'fill' phase takes the tank to "
                                         r"110 m³ at t=32, above full_volume=100 m³\. "
                                         r"Each cycle fills 50 m³ and draws off 40 m³"):
        p.solve(t_span=(0.0, 54.0))
    # Over one cycle the tank only fills to the brim, so that solve runs.
    sol = p.solve(t_span=(0.0, 27.0), t_eval=jnp.asarray([27.0]), rtol=1e-8)
    assert float(sol.state[-1, sbr_model.n_species]) == pytest.approx(60.0, rel=1e-6)


@pytest.mark.parametrize("feed", ["batch", "storage"])
def test_a_decant_that_empties_the_tank_is_refused_before_the_solve(make_small_sbr_plant, feed):
    """Decanting more than the tank holds drove V to the 1e-9 guard and the
    solve died with a step-budget error about stiffness. A 100 m3 tank decanting
    12 m3/s for 5 s draws 60 m3 per cycle against a 50 m3 fill: from the
    50 m3 heel it is empty in the fifth cycle. A holding volume can only draw
    less than feed_flow, so it is refused there too."""
    p = make_small_sbr_plant(feed, decant_flow=12.0)
    with pytest.raises(ValueError, match=r"runs dry: its 'decant' phase draws the tank down "
                                         r"to 0 m³ at t=133.*fills at most 50 m³ "
                                         r"and draws off 60 m³; lower decant_flow"):
        p.solve(t_span=(0.0, 135.0))


def test_lowering_the_decant_as_the_refusal_says_solves(
    sbr_model, make_small_sbr_plant, feed_mode_run
):
    """Following the runs-dry advice (decant_flow 12 -> 10 m3/s) balances the
    batch cycle, and the tank is back at its 50 m3 heel after five cycles."""
    p, _ = feed_mode_run("batch")
    assert p.units["sbr"].decant_flow == 10.0
    # Five cycles on as many save times as the shared run: its compiled solve.
    sol = _solve_on_feed_grid(p, t_eval=np.linspace(0.0, 135.0, _FEED_GRID.size))
    assert float(sol.state[-1, sbr_model.n_species]) == pytest.approx(50.0, rel=1e-5)


def test_a_storage_draw_may_fall_short_so_only_emptying_is_refused(make_small_sbr_plant):
    """A holding volume's draw can be cut back, so a schedule whose full draw
    would overfill the tank is not refused; one that empties it is."""
    sbr = make_small_sbr_plant("storage", feed_flow=20.0).units["sbr"]
    assert sbr.check_volume_schedule(sbr.initial_state(), None, {}, 0.0, 54.0) is None
    batch = make_small_sbr_plant("batch", feed_flow=20.0).units["sbr"]
    with pytest.raises(ValueError, match=r"overfills: its 'fill' phase takes the tank to "
                                         r"150 m³ at t=5"):
        batch.check_volume_schedule(batch.initial_state(), None, {}, 0.0, 54.0)


def test_an_influent_fed_continuous_tank_is_refused_when_it_overfills(make_small_sbr_plant):
    """A continuously fed tank takes its influent in every phase; with no decant
    the 50 m3/27 s influent fills the 50 m3 heel to the brim within one cycle
    (at t = 27). Its volume was not checked before; it is now refused at the
    time it passes full_volume, from the influent's own flow."""
    p = make_small_sbr_plant("continuous", decant_flow=0.0)
    with pytest.raises(ValueError, match=r"overfills: its 'fill' phase takes the tank to "
                                         r"100\.[0-9]* m³ at t=27\.[0-9]*, above "
                                         r"full_volume=100 m³\. The inflow outpaces the 0 m³"):
        p.solve(t_span=(0.0, 54.0))


def test_an_influent_fed_continuous_tank_is_refused_when_it_runs_dry(
    sbr_model, make_small_sbr_plant, feed_mode_run
):
    """Decanting 20 m3/s for 5 s draws 100 m3 a cycle against 50 m3 of
    influent: the tank empties in the first decant. The balanced 10 m3/s
    decant solves, with the closed-form volume (inflow less the decant)."""
    p = make_small_sbr_plant("continuous", decant_flow=20.0)
    with pytest.raises(ValueError, match=r"runs dry: its 'decant' phase draws the tank down "
                                         r"to .* m³ at t=2[0-9]\.[0-9]*, empty or below\. "
                                         r"Each cycle draws off 100 m³"):
        p.solve(t_span=(0.0, 54.0))
    balanced, sol = feed_mode_run("continuous")
    assert balanced.units["sbr"].decant_flow == 10.0
    assert float(sol.state[-1, sbr_model.n_species]) == pytest.approx(50.0, rel=1e-6)


def test_a_continuous_tank_fed_by_another_unit_is_not_checked(make_small_sbr_plant):
    """Fed by another unit, a continuous tank's inflow is not known before the
    solve, so its schedule is not checked: a 200 m3/s decant that would empty
    the tank is not refused."""
    sbr = make_small_sbr_plant("continuous", decant_flow=200.0).units["sbr"]
    assert sbr.check_volume_schedule(sbr.initial_state(), None, {"feed": None}, 0.0, 54.0) is None


def test_check_reports_the_overfill_solve_refuses_with_the_same_message(make_small_sbr_plant):
    """``plant.check().ok`` stayed True for a schedule ``solve`` refuses (#1372).
    Over the span a solve would run, ``check`` now reports the solve's own
    refusal, word for word, and ``raise_on_error`` raises it."""
    p = make_small_sbr_plant("batch", decant_flow=8.0)
    with pytest.raises(ValueError, match="overfills") as refused:
        p.solve(t_span=(0.0, 54.0))
    report = p.check(t_span=(0.0, 54.0))
    assert report.schedule_errors == [str(refused.value)]
    assert not report.ok
    assert f"volume budget (error): {refused.value}" in report.summary()
    with pytest.raises(ValueError, match="overfills: its 'fill' phase takes the tank to 110"):
        p.check(raise_on_error=True, t_span=(0.0, 54.0))
    # Over one cycle (the default span) the tank only reaches the brim, as the
    # one-cycle solve in the test above shows, so nothing is reported.
    assert p.check().schedule_errors == []


def test_check_reads_one_cycle_by_default(make_small_sbr_plant):
    """With no span, ``check`` reads one 27 s cycle: a decant that empties the
    tank in the first cycle is reported, and a balanced cycle passes."""
    dry = make_small_sbr_plant("continuous", decant_flow=20.0).check()
    assert not dry.ok
    assert len(dry.schedule_errors) == 1
    assert dry.schedule_errors[0].startswith("SBRUnit 'sbr' runs dry: its 'decant' phase")
    balanced = make_small_sbr_plant("batch").check(t_span=(0.0, 135.0))
    assert balanced.ok and balanced.schedule_errors == []


def test_check_reports_the_inlet_flow_solve_refuses_with_the_same_message(make_small_sbr_plant):
    """``plant.check().ok`` stayed True for a batch-fed SBR whose continuous
    influent ``solve`` refuses (#1390). ``check`` now reports the solve's own
    refusal, word for word, over one cycle by default and over a given span,
    and ``raise_on_error`` raises it; the fill-only feed passes."""
    p = make_small_sbr_plant("batch", Q=50.0 / 27.0)
    with pytest.raises(ValueError, match="has feed='batch', but its inlet delivers") as refused:
        p.solve(t_span=(0.0, 27.0))
    report = p.check()
    assert report.inlet_flow_errors == [str(refused.value)]
    assert report.schedule_errors == []
    assert not report.ok
    assert f"inlet flow (error): {refused.value}" in report.summary()
    assert p.check(t_span=(0.0, 27.0)).inlet_flow_errors == [str(refused.value)]
    with pytest.raises(ValueError, match=r"^SBRUnit 'sbr' has feed='batch', but its inlet "
                                         r"delivers Q=1\.85185 at t=5e-06, in a fill phase"):
        p.check(raise_on_error=True)
    fill_only = make_small_sbr_plant("batch").check(t_span=(0.0, 135.0))
    assert fill_only.ok and fill_only.inlet_flow_errors == []


def test_check_reports_the_inlet_flow_only_over_the_span_it_is_given(make_small_sbr_plant):
    """An influent that follows the fill schedule for the first cycle and then
    flows in the second cycle's react phase is refused by a two-cycle solve.
    The default one-cycle ``check`` cannot see it; ``check`` over the solve's
    span reports it with the solve's own message."""
    p = make_small_sbr_plant(
        "batch", Q="10*(1 - step(mod(t, 27) - 5)) + 3*step(t - 36)*(1 - step(t - 38))"
    )
    with pytest.raises(ValueError, match="at t=37, in a phase that is not a fill") as refused:
        p.solve(t_span=(0.0, 54.0))
    assert p.check().ok
    assert p.check(t_span=(0.0, 54.0)).inlet_flow_errors == [str(refused.value)]


def test_check_reports_a_batch_sbr_fed_by_another_unit(sbr_model, make_small_sbr_plant):
    """A batch SBR fed by another unit cannot have its flow checked, so
    ``solve`` refuses it with a :class:`WiringError`; ``check`` reports it with
    the same message."""
    from aquakin.plant import MixerUnit, Plant, WiringError
    from aquakin.plant.influent import InfluentExpression

    p = Plant("mixed_sbr", time_unit="s")
    p.add_unit(MixerUnit("mix", ["a"], sbr_model))
    p.add_unit(make_small_sbr_plant("batch").units["sbr"])
    p.add_influent("feed", InfluentExpression(sbr_model, Q=1.0, composition={"A": 1.0}),
                   to="mix.a")
    p.connect("mix", "sbr.feed")
    with pytest.raises(WiringError, match="another unit feeds it") as refused:
        p.solve(t_span=(0.0, 27.0))
    assert p.check().inlet_flow_errors == [str(refused.value)]


def _held_at_15C(sbr_model, phases, **settings):
    """The small SBR held at 15 deg C, with the phases and settings given."""
    return SBRUnit("sbr", sbr_model, phases, full_volume=100.0, decant_flow=10.0,
                   settling=InterfaceSettling(v_settle=2.0, area=10.0, remix_rate=1.0),
                   particulate_species=["B"], initial_fraction=0.5,
                   conditions={"T": 288.15}, **settings)


@pytest.mark.parametrize("t", [20.0, 24.7])   # in the decant, in the waste draw
def test_the_sbr_outlets_are_at_its_temperature_and_the_overflow_at_the_feeds(sbr_model, t):
    """The SBR runs its kinetics at its static 15 deg C, so its decant and waste
    leave at 288.15 K whatever the feed's 30 deg C; the holding volume's
    overflow is the feed, at its temperature. A feed with no temperature leaves
    every outlet without one."""
    sbr = _held_at_15C(sbr_model, _waste_phases(), feed="storage", feed_flow=10.0, storage_volume=60.0,
                       waste_flow=10.0)
    params = sbr_model.default_parameters()
    C = sbr_model.default_concentrations()
    warm = {"feed": Stream(Q=jnp.asarray(2.0), C=C, model=sbr_model, scalars={"T": jnp.asarray(303.15)})}
    out = sbr.compute_outputs(jnp.asarray(t), sbr.initial_state(), warm, params)
    assert {port: float(s.scalars["T"]) for port, s in out.items()} == pytest.approx(
        {"effluent": 288.15, "waste": 288.15, "overflow": 303.15}, rel=1e-12)
    agnostic = {"feed": Stream(Q=jnp.asarray(2.0), C=C, model=sbr_model)}
    out = sbr.compute_outputs(jnp.asarray(t), sbr.initial_state(), agnostic, params)
    assert all("T" not in s.scalars for s in out.values())


def test_sbr_effluent_mixed_with_a_warm_stream_takes_the_flow_weighted_temperature(sbr_model):
    """10 m3/s of decant at 15 deg C mixed with 0.01 m3/s at 30 deg C is at
    (10 × 288.15 + 0.01 × 303.15) / 10.01 K: the decant once carried no
    temperature, so the mix took the small stream's 30 deg C."""
    from aquakin.plant.mixer import MixerUnit
    from aquakin.plant.results import PlantSolution

    plant = Plant("sbr_mix", time_unit="s")
    phases = [SBRPhase("fill", 5.0, feed=True), SBRPhase("react", 15.0, mixed=True),
              SBRPhase("decant", 5.0, decant=True), SBRPhase("idle", 2.0)]
    plant.add_unit(_held_at_15C(sbr_model, phases, feed="batch", feed_flow=10.0))
    plant.add_unit(MixerUnit("mix", input_port_names=["sbr", "side"], model=sbr_model))
    plant.add_influent("feed", InfluentExpression(sbr_model, Q=SMALL_SBR_FILL_ONLY_Q, T=288.15,
                                                  composition={"A": 1.0}), to="sbr.feed")
    plant.add_influent("side", InfluentExpression(sbr_model, Q=0.01, T=303.15,
                                                  composition={"A": 1.0}), to="mix.side")
    plant.connect("sbr.effluent", "mix.sbr")
    t = jnp.asarray([22.0])                          # in the decant
    sol = PlantSolution(t=t, state=plant.initial_state()[None, :], plant=plant,
                        params=plant.default_parameters())
    expected = (10.0 * 288.15 + 0.01 * 303.15) / 10.01
    assert float(sol.stream("mix.out").T[0]) == pytest.approx(expected, rel=1e-12)
