"""``Plant.steady_state`` warns of a steady state without an organism the plant keeps (#2198).

The plant is a digester fed acetate alone. It has two stable steady states, healthy and
soured, and settles healthy from its start. Which one the search returns is set by the
test, not left to the search: ``soured`` hands the steady solve the failed state.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin.plant.steady_solve as steady_solve
from aquakin import CheckWarning
from aquakin.integrate._solver import StepBudgetError
from aquakin.plant import (
    ADM1DigesterUnit,
    Aeration,
    CSTRUnit,
    InfluentSeries,
    Plant,
    WashedOutWarning,
)
from aquakin.plant.biogas import per_day_factor
from aquakin.plant.bsm import build_bsm2
from aquakin.plant.results import SteadyStateResult
from aquakin.plant.washed_out import warn_washed_out, washed_out


@pytest.fixture(scope="module")
def digester(adm1):
    plant = Plant("acetate", time_unit="d")
    plant.add_unit(ADM1DigesterUnit(name="dig", model=adm1, volume=2000.0))
    feed = InfluentSeries.constant(adm1, Q=100.0, S_ac=20.0, S_su=0.0, S_IN=0.02, S_IC=0.02, S_cat=0.1)
    plant.add_influent("feed", feed, to="dig")
    return plant


@pytest.fixture(scope="module")
def failed_state(digester, adm1):
    """The soured steady state, from a start without acetate users."""
    y0 = digester.initial_state().at[adm1.species_index["X_ac"]].set(0.0)
    found = digester.steady_state(y0=y0, check_washout=False)
    assert found.converged and float(found.state[adm1.species_index["S_ac"]]) > 15.0
    return found.state


@pytest.fixture
def soured(monkeypatch, failed_state):
    """The search finds the failed state, whatever the start."""
    monkeypatch.setattr(
        steady_solve, "_cached_steady_forward", lambda *a, **k: (failed_state, 1e-9, 20, True))
    return failed_state


def _washout_warnings(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    return result, [w for w in caught if issubclass(w.category, WashedOutWarning)]


def test_a_failed_digester_that_the_plant_does_not_reach_warns(digester, soured):
    """The state returned is still the one found, and the warning points at the caller."""
    found, (warned,) = _washout_warnings(lambda: digester.steady_state(fallback=False))
    np.testing.assert_array_equal(found.state, soured)
    assert found.converged and found.method == "ptc"
    assert "ac (X_ac)" in str(warned.message) and " in dig, " in str(warned.message)
    assert "check_washout=False" in str(warned.message)
    assert warned.filename == __file__


def test_a_lost_organism_makes_the_check_suspect(digester, soured):
    """The soured state is a stable steady state, so it passes the other two findings and stays
    converged. One event, one warning, which is a ``CheckWarning`` too."""
    with pytest.warns(CheckWarning) as caught:
        found = digester.steady_state(fallback=False)
    assert [type(w.message) for w in caught if issubclass(w.category, CheckWarning)] == [WashedOutWarning]
    assert found.converged and found.check.status == "suspect"
    assert [(f.name, f.status) for f in found.check.findings] == [
        ("stays put", "ok"), ("at rest", "ok"), ("reached", "suspect")]
    assert "without ac (X_ac)" in found.check.reasons()
    alone, warned = _washout_warnings(lambda: digester.steady_state(fallback=False, check=False))
    assert alone.check is None and len(warned) == 1  # its own switch


def test_the_check_can_be_skipped(digester, soured, monkeypatch):
    monkeypatch.setattr(steady_solve, "_forward_fallback", None)  # a forward run would fail
    _, warned = _washout_warnings(lambda: digester.steady_state(check_washout=False))
    assert warned == []


def test_the_check_reads_the_design_and_the_fallback_options(digester, soured, adm1):
    """It integrates what the search solved, with ``fallback_kwargs``: a run stopped after a
    day has not settled, so the warning says it is not confirmed."""
    _, (warned,) = _washout_warnings(lambda: digester.steady_state(fallback_kwargs={"max_time": 1.0}))
    assert "could not be confirmed" in str(warned.message) and "after 1 d" in str(warned.message)


def test_a_sensitivity_passes_the_switch_on(digester, soured):
    out = dict(output_fn=lambda y: y[:1], wrt=[0])
    _, warned = _washout_warnings(lambda: digester.steady_state_sensitivity(**out))
    assert len(warned) == 1
    _, warned = _washout_warnings(lambda: digester.steady_state_sensitivity(check_washout=False, **out))
    assert warned == []


def test_a_true_washout_is_silent_on_an_hour_clock(asm1):
    """The forward run gets days enough on any clock. Without air these nitrifiers cannot
    grow, and at a residence time of 24 d they were still on their way out after 1000 h, and
    were reported as kept."""
    plant = Plant("p", time_unit="h")
    plant.add_unit(CSTRUnit(name="tank", model=asm1, volume=1000.0, input_port_names=["inlet"], conditions={"T": 293.15}))
    feed = InfluentSeries.constant(asm1, SS=60.0, SNH=30.0, XB_H=100.0, Q=1000.0 / 24.0)  # m3/d, as the model's clock
    plant.add_influent("feed", feed, to="tank.inlet")
    start = plant.initial_state()
    found, warned = _washout_warnings(lambda: plant.steady_state(y0=start))
    assert found.converged and found.method == "ptc"
    assert [o.biomass for o in washed_out(plant, start, found.state)] == ["XB_A"]
    assert warned == []


@pytest.mark.parametrize("time_unit, max_time", [("d", 1000.0), ("h", 24_000.0)])
def test_an_organism_grows_back_from_the_washed_out_state(asm1, time_unit, max_time):
    """The nitrifiers of an aerated tank wash out down to a trace when they grow slowly.
    Every rate is then so small that the next search, with their usual growth rate, starts
    within its tolerance, and so does the forward run; both must go on to the steady state
    the plant settles in, not stop at the one it leaves."""
    plant = Plant("p", time_unit=time_unit)
    plant.add_unit(CSTRUnit(
        name="tank", model=asm1, volume=1000.0, input_port_names=["inlet"], conditions={"T": 293.15},
        aeration=Aeration(kla=100.0 * per_day_factor(plant) ** -1, do_sat=8.0)))
    feed = InfluentSeries.constant(asm1, SS=60.0, SNH=30.0, XB_H=10.0, SALK=7.0, Q=100.0)
    plant.add_influent("feed", feed, to="tank.inlet")
    usual = plant.default_parameters()
    slow = usual.at[plant.parameter_index("asm1.muA")].set(0.1)

    def nitrifiers(result):
        return plant.named_state(result.state)["tank"]["XB_A"]

    healthy = plant.steady_state(usual)
    lost = plant.steady_state(slow, y0=healthy.state)
    assert lost.converged and 0.0 < nitrifiers(lost) < 1e-4
    start = lost.state.at[asm1.species_index["XB_A"]].set(1e-12)  # after some more time
    refused = plant.steady_state(usual, y0=start, fallback=False)
    assert not refused.converged and refused.residual <= 1e-6  # a steady state, but unstable
    back = plant.steady_state(usual, y0=start, fallback_kwargs={"max_time": max_time})
    assert back.converged and nitrifiers(back) > 1.0
    np.testing.assert_allclose(back.state, healthy.state, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("given", [
    dict(tol=jnp.asarray(1e-6), fallback_kwargs={"max_time": 1.0}),
    dict(fallback_kwargs={"max_time": 1.0, "criterion": "norm", "ss_rtol": jnp.asarray(1e-3)}),
])
def test_the_fallback_takes_its_tolerances_as_arrays(digester, given):
    """The key its compiled program is kept under is made of plain numbers."""
    assert digester.steady_state(max_iter=1, **given).method == "ptc->forward"


def test_a_traced_solve_makes_no_check(digester, monkeypatch):
    monkeypatch.setattr(steady_solve, "warn_washed_out", None)  # calling it would fail
    y0 = digester.initial_state()
    assert jax.jit(lambda p: digester.steady_state(p, y0=y0).state)(digester.default_parameters()).shape == y0.shape


def test_the_forward_run_is_compiled_once(digester):
    """Repeated runs of one plant at one influent time share their program; another time or
    tolerance does not."""
    digester._solve_cache.invalidate()
    run = digester._steady_forward_frozen
    params, y0 = digester.default_parameters(), digester.initial_state()

    def programs():
        return sum(key[0] == "forward" for key in digester._solve_cache.steady_jit)

    first = run(steady_solve._steady_rhs(digester, 0.0, params, None)[0], params, y0, max_time=1.0)
    again = run(steady_solve._steady_rhs(digester, 0.0, params, None)[0], params, y0, max_time=1.0)
    assert programs() == 1
    np.testing.assert_array_equal(first.state, again.state)
    run(steady_solve._steady_rhs(digester, 5.0, params, None)[0], params, y0, max_time=1.0)
    run(steady_solve._steady_rhs(digester, 0.0, params, None)[0], params, y0, max_time=2.0)
    assert programs() == 3


# --- the check itself, on a tank whose states are given -----------------------------


@pytest.fixture(scope="module")
def tank(asm1):
    """Two ASM1 tanks in series, of which the check reads only the states."""
    plant = Plant("p", time_unit="d")
    for name, port in (("one", "inlet"), ("two", "inlet")):
        plant.add_unit(CSTRUnit(name=name, model=asm1, volume=100.0, input_port_names=[port], conditions={"T": 293.15}))
    plant.add_influent("feed", InfluentSeries.constant(asm1, SS=60.0, Q=10.0), to="one.inlet")
    plant.connect("one", "two")
    return plant


def _state(tank, asm1, one, two=0.0, hetero=100.0):
    species = asm1.species_index
    y = np.zeros(2 * asm1.n_species)
    for i, nitrifiers in enumerate((one, two)):
        y[i * asm1.n_species + species["XB_A"]] = nitrifiers
        y[i * asm1.n_species + species["XB_H"]] = hetero
    return jnp.asarray(y)


@pytest.mark.parametrize("one, two, lost", [
    (0.099, 0.099, ["one", "two"]),  # below a thousandth of the start's 100
    (0.101, 0.101, []),
    (0.0, 100.0, ["one"]),  # the other tank does not hide it
])
def test_an_organism_is_lost_below_a_thousandth_unit_by_unit(tank, asm1, one, two, lost):
    tank.initial_state()
    found = washed_out(tank, _state(tank, asm1, 100.0, 100.0), _state(tank, asm1, one, two))
    assert [(o.unit, o.biomass) for o in found] == [(unit, "XB_A") for unit in lost]


def test_an_organism_that_only_passes_through_is_not_lost(bsm2_asm1):
    """BSM2's primary clarifier starts with nitrifiers that its feed does not bring. Nothing
    grows there, so that they go says nothing about the plant, and needs no forward run."""
    plant = build_bsm2(asm1_model=bsm2_asm1)
    start = plant.initial_state()
    at = int(plant.named_state(jnp.arange(start.size, dtype=float))["primary"]["XB_A"])
    assert float(start[at]) > 0.0
    assert washed_out(plant, start, start.at[at].set(0.0)) == []


def test_an_organism_the_start_did_not_hold_is_not_lost(tank, asm1):
    tank.initial_state()
    assert washed_out(tank, _state(tank, asm1, 0.0), _state(tank, asm1, 0.0)) == []


def test_an_organism_held_by_a_biofilm_is_not_lost(asm1):
    """Nitrifiers gone from the liquid of an IFAS tank still live on its carriers."""
    from tests.integration.test_ifas import _ifas

    unit = _ifas(asm1)
    plant = Plant("p", time_unit="d")
    plant.add_unit(unit)
    plant.add_influent("feed", InfluentSeries.constant(asm1, SS=60.0, Q=10.0), to="r.in")
    start = plant.initial_state()
    names = unit.state_names()
    liquid = start.at[names.index("XB_A")].set(0.0)
    assert float(start[names.index("XB_A")]) > 0.0
    assert washed_out(plant, start, liquid) == []
    films = jnp.asarray([i for i, n in enumerate(names) if n.endswith("XB_A")])
    assert [o.biomass for o in washed_out(plant, start, start.at[films].set(0.0))] == ["XB_A"]


def test_a_model_that_declares_no_populations_is_not_checked(simple_model):
    plant = Plant("p", time_unit="s")
    plant.add_unit(CSTRUnit(name="tank", model=simple_model, volume=1.0, input_port_names=["inlet"], conditions={"T": 293.15}))
    plant.add_influent("feed", InfluentSeries.constant(simple_model, Q=1.0), to="tank.inlet")
    start = plant.initial_state() + 1.0
    assert washed_out(plant, start, 0.0 * start) == []


def _check(tank, asm1, run, *, converged=True, method="ptc", end=0.0):
    tank.initial_state()
    result = SteadyStateResult(state=_state(tank, asm1, end), converged=converged, method=method)
    return _washout_warnings(lambda: warn_washed_out(tank, _state(tank, asm1, 100.0), result, run))[1]


def _never():
    raise AssertionError("no forward run was needed")


def test_a_true_washout_is_silent(tank, asm1):
    """The plant loses the organism in time too, settled or still on its way down."""
    for converged in (True, False):
        run = SteadyStateResult(state=_state(tank, asm1, 1e-6), converged=converged, time=50.0)
        assert _check(tank, asm1, lambda run=run: run) == []


@pytest.mark.parametrize("settled, said", [
    (True, "the plant settles with them, so it does not reach the state returned"),
    (False, "still held them after 50 d, so it probably does not reach the state returned. That could not be confirmed"),
])
def test_an_organism_the_plant_keeps_is_named(tank, asm1, settled, said):
    """Heterotrophs, which neither state loses, are not."""
    run = SteadyStateResult(state=_state(tank, asm1, 80.0), converged=settled, time=50.0)
    (warned,) = _check(tank, asm1, lambda: run)
    assert "without A (XB_A) in one, which" in str(warned.message) and said in str(warned.message)


def test_a_forward_run_that_fails_is_reported(tank, asm1):
    def fails():
        raise StepBudgetError("out of steps")

    (warned,) = _check(tank, asm1, fails)
    assert "could not be confirmed" in str(warned.message) and "failed" in str(warned.message)


@pytest.mark.parametrize("result", [dict(converged=False), dict(method="ptc->forward"), dict(end=90.0)])
def test_no_forward_run_where_there_is_nothing_to_check(tank, asm1, result):
    assert _check(tank, asm1, _never, **result) == []
