"""A steady state is checked apart from the search that found it (#2136).

The plant is a 100 m3 tank fed 50 m3/d (D = 0.5 per day) of substrate at 0.1 kg/m3, whose
biomass settles at S* = Ks D / (mumax - D) = 1/300 kg/m3 and X* = Y (S0 - S*). Washed out, a
trace of biomass grows by 2 * 0.1 / 0.11 - 0.5 = 1.318 per day. Past searches returned that
state as converged; here ``trusting`` takes the search's own test of stability away, so that it
does so again.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
import aquakin.integrate.steady as steady
import aquakin.plant.steady_check as plant_check
from aquakin import CheckWarning
from aquakin.plant import CSTRUnit, InfluentSeries, Plant, StorageTank, TakacsClarifier
from aquakin.plant.biogas import per_day_factor
from aquakin.plant.bsm import build_bsm1
from aquakin.plant.results import SteadyStateResult
from tests.integration.test_steady_path import BSM1_FEED

S_STAR = 1.0 / 300.0
HEALTHY = np.array([S_STAR, 0.5 * (0.1 - S_STAR)])


def _plant(chemostat_kg, time_unit="d"):
    plant = Plant("chemostat", time_unit=time_unit)
    plant.add_unit(CSTRUnit(name="tank", model=chemostat_kg, volume=100.0, input_port_names=["inlet"],
                            conditions={"T": 293.15}))
    plant.add_influent("feed", InfluentSeries.constant(chemostat_kg, Q=50.0, S=0.1, X=0.0), to="tank.inlet")
    return plant


@pytest.fixture(scope="module")
def plant(chemostat_kg):
    return _plant(chemostat_kg)


@pytest.fixture
def trusting(monkeypatch, chemostat_kg):
    """A plant whose search takes any root for a stable one."""
    monkeypatch.setattr(steady, "root_growth_rate", lambda *a, **k: jnp.asarray(-1.0))
    return _plant(chemostat_kg)


def _caught(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    return result, [w for w in caught if issubclass(w.category, (CheckWarning, RuntimeWarning))]


@pytest.mark.parametrize("left", [1e-15, 1e-24])
def test_a_washed_out_state_the_search_trusts_is_not_converged(trusting, left):
    """#1583 (the search lowers the biomass to next to nothing) and #2271 (a sweep that starts
    from what an earlier search left). One message, and no forward run to say it again."""
    start = jnp.array([0.1, left])
    believed, silent = _caught(lambda: trusting.steady_state(y0=start, check=False, check_washout=False))
    assert believed.converged and believed.check is None and silent == []  # as it was
    np.testing.assert_allclose(believed.state, [0.1, 0.0], atol=1e-12)

    found, (warned,) = _caught(lambda: trusting.steady_state(y0=start))
    assert found.converged is False and found.check.status == "failed"
    np.testing.assert_array_equal(found.state, believed.state)
    assert type(warned.message) is CheckWarning and warned.filename == __file__
    assert "a small disturbance grows by 132 % per day, most in tank.X" in str(warned.message)


def test_a_forward_run_that_stops_at_washout_is_not_converged(plant):
    """Started there, every rate is already small: the run stops at once and was converged."""
    start = jnp.array([0.1, 1e-12])
    believed, silent = _caught(lambda: plant.run_to_steady_state(y0=start, check=False))
    assert believed.converged and believed.check is None and silent == []
    found, (warned,) = _caught(lambda: plant.run_to_steady_state(y0=start))
    assert not found.converged and "most in tank.X" in str(warned.message)
    # Nor one that the run's error took below zero, where the rates do not show the growth.
    below = plant.run_to_steady_state(y0=start, check=False)
    below.state = jnp.array([0.1, -1e-15])
    with pytest.warns(CheckWarning, match=r"most in tank\.X"):
        plant_check.check_found_state(
            plant._solution_plant(), below, start, (plant.default_parameters(), 0.0, None), True, remedy="Look.")
    assert not below.converged


def test_a_loose_test_on_seconds_is_not_converged(chemostat_kg):
    """#2016: 1e-6 per second was the default there, 0.0864 per day. The advice, the default,
    gives the steady state."""
    plant = _plant(chemostat_kg, "s")
    assert per_day_factor(plant) == 86400.0
    start = jnp.array([0.1, 0.01])
    believed = plant.run_to_steady_state(y0=start, tol=1e-6, check=False)
    assert believed.converged and np.max(np.abs(believed.state / HEALTHY - 1.0)) > 0.01
    with pytest.warns(CheckWarning, match="would still move by"):
        found = plant.run_to_steady_state(y0=start, tol=1e-6)
    assert not found.converged
    right = plant.run_to_steady_state(y0=start)
    assert right.converged and right.check.status == "ok"
    np.testing.assert_allclose(right.state, HEALTHY, rtol=1e-3)


@pytest.mark.parametrize("options", [
    {}, {"colored_jacobian": True}, {"max_iter": 1},
    {"design": {"influent": {"feed": {"Q": jnp.asarray(50.0), "C": jnp.asarray([0.1, 0.0])}}}},
], ids=["search", "coloured", "forward fallback", "design"])
def test_a_right_steady_state_passes_on_every_route(plant, options):
    found, warned = _caught(lambda: plant.steady_state(y0=jnp.array([0.1, 0.01]), **options))
    assert warned == [] and found.converged and found.check.status == "ok"
    assert [f.name for f in found.check.findings] == ["stays put", "at rest"]
    np.testing.assert_allclose(found.state, HEALTHY, rtol=1e-4)


def test_each_unit_is_a_block_of_its_own(chemostat_kg, monkeypatch):
    """What is small beside one unit's states is not small for another's."""
    plant = _plant(chemostat_kg)
    plant.add_unit(CSTRUnit(name="second", model=chemostat_kg, volume=10.0, input_port_names=["inlet"],
                            conditions={"T": 293.15}))
    plant.connect("tank", "second")
    cases, check = [], plant_check.check_steady
    monkeypatch.setattr(plant_check, "check_steady", lambda case: cases.append(case) or check(case))
    assert plant.steady_state(y0=jnp.array([0.1, 0.01, 0.1, 0.01])).check.status == "ok"
    assert [block.tolist() for block in cases[0].blocks] == [[0, 1], [2, 3]]
    assert [cases[0].name(i) for i in range(4)] == ["tank.S", "tank.X", "second.S", "second.X"]


def test_a_search_that_does_not_finish_is_not_checked(plant):
    found = plant.steady_state(y0=jnp.array([0.1, 0.01]), max_iter=1, fallback=False)
    assert not found.converged and found.check is None


def test_nothing_is_checked_under_a_trace(plant, monkeypatch):
    """``check`` is ``None`` under ``jit``, ``grad`` and ``vmap``, and nothing is computed for
    it; the gradient is that of the closed form, dS*/dKs = D / (mumax - D) = 1/3."""
    monkeypatch.setattr(plant_check, "check_steady", None)  # calling it would fail
    params, Ks = plant.default_parameters(), plant.parameter_index("monod_chemostat_kg.growth.Ks")
    read = []

    def S(value):
        found = plant.steady_state(params.at[Ks].set(value), y0=jnp.asarray(HEALTHY))
        read.append(found.check)
        return found.state[0]

    assert float(jax.jit(S)(0.01)) == pytest.approx(S_STAR, rel=1e-9)
    assert float(jax.grad(S)(0.01)) == pytest.approx(1.0 / 3.0, rel=1e-6)
    np.testing.assert_allclose(jax.vmap(S)(jnp.array([0.01, 0.02])), [S_STAR, 2.0 * S_STAR], rtol=1e-6)
    assert read and set(read) == {None}


def test_a_traced_state_is_left_as_its_search_judged_it(plant, monkeypatch):
    """A result whose verdict is known but whose state is traced has no value to check."""
    monkeypatch.setattr(plant_check, "check_steady", None)  # calling it would fail

    def checked(state):
        result = SteadyStateResult(state=state, converged=True)
        at = (plant.default_parameters(), 0.0, None)
        plant_check.check_found_state(plant._solution_plant(), result, HEALTHY, at, True, remedy="Look.")
        assert result.converged is True and result.check is None
        return result.state

    np.testing.assert_array_equal(jax.jit(checked)(jnp.asarray(HEALTHY)), HEALTHY)


def test_a_screen_says_which_samples_failed(trusting):
    """Each sample is a search of its own, checked as one: of two growth rates started without
    biomass to speak of, both end at washout, which the slower keeps (0.2 * 0.1 / 0.11 < 0.5)."""
    options = dict(output_fn=lambda y: y[:1], wrt=["monod_chemostat_kg.growth.mumax"], n_samples=8, seed=0,
                   y0=jnp.array([0.1, 1e-15]), continuation=False, check_washout=False)  # fmt: skip
    with pytest.warns(CheckWarning, match=r"most in tank\.X"):
        screen = trusting.steady_state_dgsm(np.array([[0.2, 2.0]]), **options)
    converged = np.asarray(screen.converged)
    assert 0 < converged.sum() < 8
    with warnings.catch_warnings():
        warnings.simplefilter("error", CheckWarning)
        unchecked = trusting.steady_state_dgsm(np.array([[0.2, 2.0]]), check=False, **options)
    assert np.all(unchecked.converged)
    np.testing.assert_array_equal(unchecked.outputs, screen.outputs)


def test_a_norm_test_that_has_warned_is_not_said_twice(plant):
    """The norm test's own warning names the state that still moves; the result carries the
    check's finding, and is not converged."""
    start = jnp.array([0.1, 0.01])
    loose = dict(y0=start, criterion="norm", ss_rtol=1e-6, ss_atol=3e-4)
    found, (warned,) = _caught(lambda: plant.run_to_steady_state(**loose))
    assert "norm test reported convergence" in str(warned.message)
    assert not found.converged and found.check.status == "failed"


@pytest.fixture(scope="module")
def tanks(chemostat_kg):
    return aquakin.TanksInSeries(chemostat_kg, aquakin.SpatialConditions.uniform(T=293.15), 2, 4.0,
                                 inlet={"S": 0.1, "X": 0.0})


def _film(chemostat_kg):
    """A chemostat with a film so thin that it holds next to nothing."""
    return aquakin.BiofilmReactor(
        chemostat_kg, aquakin.SpatialConditions.uniform(1, T=293.15), n_layers=1, thickness=1e-6,
        area_per_volume=1e-3, diffusivity=1e-4, boundary_layer=1e-4, boundary_diffusivity=1e-4,
        fixed_mask=np.zeros(2, bool), feed=jnp.array([0.1, 0.0]), dilution_rate=0.5)  # fmt: skip


def test_a_reactors_steady_profile_is_checked(tanks):
    """Two tanks of 2 d each: the first is the plant's tank."""
    found = tanks.steady_state(guess=jnp.array([0.1, 0.01]))
    assert found.converged and found.check.status == "ok"
    np.testing.assert_allclose(found.profile[0, 0], HEALTHY, rtol=1e-6)
    assert tanks.steady_state(guess=jnp.array([0.1, 0.01]), check=False).check is None
    traced = []
    jax.jit(lambda g: traced.append(tanks.steady_state(guess=g)) or traced[0].C)(jnp.array([0.1, 0.01]))
    assert traced[0].check is None
    assert tanks.solve(jnp.array([0.1, 0.01]), (0.0, 1.0)).check is None  # a time integration


@pytest.mark.parametrize("kind, place", [("tanks", "X in cell 0"), ("film", "X in biofilm layer 1")])
def test_a_reactors_washed_out_profile_is_not_converged(chemostat_kg, monkeypatch, kind, place):
    monkeypatch.setattr(steady, "root_growth_rate", lambda *a, **k: jnp.asarray(-1.0))
    start = jnp.array([0.1, 1e-20])
    if kind == "tanks":
        reactor = aquakin.TanksInSeries(chemostat_kg, aquakin.SpatialConditions.uniform(T=293.15), 1, 2.0,
                                        inlet={"S": 0.1, "X": 0.0}, settings=aquakin.SolverSettings(rtol=1e-7))
        solve = lambda **k: reactor.steady_state(guess=start, **k)
    else:
        film, params = _film(chemostat_kg), chemostat_kg.default_parameters()
        solve = lambda **k: film.steady_state(start, params, warmup=0.0, **k)
    assert solve(check=False).converged
    found, (warned,) = _caught(solve)
    assert found.converged is False and found.check.status == "failed"
    assert place in str(warned.message) and warned.filename == __file__


def test_a_full_storage_tank_is_at_rest(asm1):
    """Its inflow fades to nothing as it fills, so what it holds makes for the inflow's
    composition ever more slowly and never gets there. In 10,000 days more it does not move."""
    plant = Plant("s", time_unit="d")
    plant.add_unit(StorageTank(name="store", model=asm1, volume=500.0))
    feed = dict(SS=100, XS=100, XI=30, SNH=25, SALK=7)
    plant.add_influent("feed", asm1.influent(feed, Q=100.0), to="store.in")
    found = plant.run_to_steady_state()
    assert found.converged and found.check.status == "ok"
    later = plant.solve((0.0, 1e4), jnp.array([1e4]), y0=found.state).final_state
    np.testing.assert_allclose(later, found.state, rtol=1e-5, atol=1e-5)


def test_settlers_that_each_switch_on_their_own_pass(asm1):
    """Five layers of each hold the same solids, and rounding decides which side of its switch a
    settler ends on. Of the states close by, 1 in 30 is on the right side of all six."""
    plant, n = Plant("settlers", time_unit="d"), 6
    for i in range(n):
        plant.add_unit(TakacsClarifier(
            f"c{i}", asm1, area=1500.0, height=4.0, underflow_Q=18831.0, interface_flux="takacs",
            composition_mode="lumped_tss", soluble_holdup=True))  # fmt: skip
        plant.add_influent(f"f{i}", InfluentSeries.constant(asm1, XB_H=1800.0, XI=800.0, Q=36892.0), to=f"c{i}")
    found, at = plant.steady_state(), (plant.default_parameters(), 0.0, None)
    assert found.converged
    compiled, draws = plant._solution_plant(), np.random.default_rng(0)
    state, size = np.array(found.state), found.state.size // n
    for i in range(n):  # to the side where the Jacobian shows a growth
        own = slice(i * size, (i + 1) * size)
        while True:
            moved = state.copy()
            moved[own] *= 1.0 + 1e-9 * draws.uniform(-1.0, 1.0, size)
            if np.linalg.eigvals(plant_check.rates_at(compiled, moved, *at)[1][own, own]).real.max() > 1.0:
                break
        state = moved
    believed = SteadyStateResult(state=jnp.asarray(state), converged=True)
    plant_check.check_found_state(compiled, believed, found.state, at, True, remedy="Look.")
    assert believed.converged and believed.check.findings[0].status == "could not tell"


@pytest.mark.slow
def test_bsm1_where_the_settling_flux_switches(asm1):
    """With the ``takacs`` flux several settler layers hold the same solids and the flux between
    them switches at the steady state, whose Jacobian shows growths of hundreds per day that
    the plant does not have. It is the published steady state (tank-5 ammonia 1.73 g N/m3), and
    passes; the same settler with the nitrifiers down to a trace, which grow back, does not."""
    plant = build_bsm1(asm1, settler_interface_flux="takacs")
    plant.add_influent("feed", asm1.influent(BSM1_FEED, Q=18446.0))
    found = plant.steady_state()  # the default start ends just on the switch, the warm one beside it
    assert found.converged and plant.named_state(found.state)["tank5"]["SNH"] == pytest.approx(1.73, abs=0.01)
    assert found.check.findings[0].status == "could not tell" and "switches" in found.check.findings[0].detail

    params = plant.default_parameters()
    slow = params.at[plant.parameter_index("asm1.muA")].set(0.1)
    lost = plant.steady_state(slow, y0=found.state, check_washout=False)
    nitrifiers = jnp.array([name == "XB_A" for unit in plant.named_state(lost.state).values() for name in unit])
    state = jnp.where(nitrifiers, 1e-9, lost.state)
    believed = SteadyStateResult(state=state, converged=True)
    with pytest.warns(CheckWarning, match="XB_A"):
        plant_check.check_found_state(
            plant._solution_plant(), believed, found.state, (params, 0.0, None), True, remedy="Look.")
    assert believed.check.findings[0].status == "failed"
