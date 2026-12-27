"""Topological sort of plant units, plant.check() wiring validation, and
editing a plant's structure after a solve."""

import random

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.core.phases import particulate_species
from aquakin.plant import Aeration, Plant, PlantCheck
from aquakin.plant._constants import lumped_tss_state, model_tss, settler_tss_factors
from aquakin.plant.bsm import bsm1_warm_start, build_bsm1
from aquakin.plant.bsm.bsm1 import BSM1_Q_AVG
from aquakin.plant.clarifier import IdealClarifier
from aquakin.plant.cstr import CSTRUnit
from aquakin.plant.mbr import MBRUnit
from aquakin.plant.mixer import MixerUnit, SetpointSplitter
from aquakin.plant.primary_clarifier import PrimaryClarifier
from aquakin.plant.sbr import SBRPhase, SBRUnit
from aquakin.plant.separators import IdealThickener
from aquakin.plant.settling import InterfaceSettling
from aquakin.plant.takacs import TakacsClarifier

_INF = {"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,
        "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}


def _is_valid_eval_order(plant) -> bool:
    """Every non-recycle edge's source precedes its destination."""
    plant._finalize_topology()
    recycles = set(plant._recycle_keys)
    posn = {u: i for i, u in enumerate(plant._unit_order)}
    for c in plant.connections:
        if c.from_unit is None or (c.from_unit, c.from_port) in recycles:
            continue
        if posn[c.from_unit] >= posn[c.to_unit]:
            return False
    return True


# ----- topological sort (construction only; fast) -------------------------

def test_insertion_order_reproduced_when_already_topological(asm1):
    """A plant whose units were added in a valid order keeps that order and the
    same recycle set (backward-compatible)."""
    plant = build_bsm1(asm1)
    plant._finalize_topology()
    assert plant._unit_order == [
        "inlet_mix", "tank1", "tank2", "tank3", "tank4", "tank5",
        "tank5_split", "clarifier", "underflow_split"]
    assert set(plant._recycle_keys) == {
        ("tank5_split", "internal_recycle"), ("underflow_split", "ras")}


@pytest.mark.parametrize("seed", range(5))
def test_arbitrary_add_order_gives_valid_topology(asm1, seed):
    """Scrambling the add order still yields a valid evaluation order with the
    recycles as back-edges."""
    plant = build_bsm1(asm1)
    random.Random(seed).shuffle(plant._insertion_order)
    assert _is_valid_eval_order(plant)
    # Every back-edge is a real connection.
    conns = {(c.from_unit, c.from_port) for c in plant.connections}
    assert all(k in conns for k in plant._recycle_keys)


def _mix_tank_split_loop(asm1, *, reverse):
    """A mix -> tank -> split loop with a split -> mix recycle. With ``reverse``
    the downstream splitter is added first, then the tank, then the upstream
    mixer (the reverse of the order the cycle is wired in)."""
    plant = Plant("rev" if reverse else "fwd", time_unit="d")
    units = [
        MixerUnit(name="mix", input_port_names=["fresh", "recycle"], model=asm1),
        CSTRUnit(name="tank", model=asm1, volume=1000.0,
                 input_port_names=["inlet"], conditions={"T": 293.15}),
        SetpointSplitter(name="split", model=asm1,
                         output_port_flows={"recycle": 1000.0}, remainder_port="out"),
    ]
    for unit in (units[::-1] if reverse else units):
        plant.add_unit(unit)
    plant.connect("mix", "tank")
    plant.connect("tank", "split")
    plant.connect("split.recycle", "mix.recycle")   # a cycle (any add order)
    plant.add_influent("feed", asm1.influent({"SS": 60.0}, Q=18446.0),
                       to="mix.fresh")
    return plant


def test_recycle_built_in_reverse_order_solves(asm1):
    """The loop built in reverse add order gets a valid evaluation order with
    exactly one back-edge, and is the same plant as the one built in forward
    order: the same right-hand side at an arbitrary state (to the recycle
    solve's 1e-8 tolerance; the two cut the cycle at different edges) and the
    same 5-day trajectory (a decade above the solve's ``rtol``)."""
    plant = _mix_tank_split_loop(asm1, reverse=True)
    plant._finalize_topology()
    assert _is_valid_eval_order(plant)
    assert len(plant._recycle_keys) == 1
    ref = _mix_tank_split_loop(asm1, reverse=False)

    rng = np.random.default_rng(0)
    y = ref.initial_state() * jnp.asarray(rng.uniform(0.5, 1.5, ref.initial_state().shape)) + 1.0
    d_ref = np.asarray(ref.derivative(y))
    assert np.max(np.abs(d_ref)) > 0.0
    np.testing.assert_allclose(np.asarray(plant.derivative(y)), d_ref, rtol=1e-8)

    kw = dict(t_span=(0.0, 5.0), t_eval=jnp.array([0.0, 5.0]), rtol=1e-4, atol=1e-3)
    sol = plant.solve(**kw)
    sol_ref = ref.solve(**kw)
    np.testing.assert_allclose(np.asarray(sol.final_state), np.asarray(sol_ref.final_state),
                               rtol=1e-3)


# ----- plant.check() -------------------------------------------------------

def test_check_ok_on_built_plant(asm1):
    plant = build_bsm1(asm1)
    plant.add_influent("feed", asm1.influent({"SS": 60.0}, Q=18446.0))
    chk = plant.check()
    assert isinstance(chk, PlantCheck)
    assert chk.ok and chk.unfed_ports == []
    # The effluent + wastage leave the plant: reported as info, not errors.
    assert "clarifier.overflow" in chk.dangling_outputs
    assert set(chk.recycles) == {"tank5_split.internal_recycle",
                                 "underflow_split.ras"}


def test_check_flags_unfed_input_port(asm1):
    plant = Plant("broken", time_unit="d")
    plant.add_unit(CSTRUnit(name="t1", model=asm1, volume=1000.0,
                            input_port_names=["inlet"], conditions={"T": 293.15}))
    plant.add_unit(CSTRUnit(name="t2", model=asm1, volume=1000.0,
                            input_port_names=["inlet"], conditions={"T": 293.15}))
    plant.connect("t1", "t2")          # t1.inlet is never fed
    chk = plant.check()
    assert not chk.ok
    assert "t1.inlet" in chk.unfed_ports
    assert "t2.out" in chk.dangling_outputs
    with pytest.raises(ValueError, match="unfed input ports"):
        plant.check(raise_on_error=True)


@pytest.mark.parametrize(
    "make",
    [
        lambda m, **k: IdealClarifier("sep", m, underflow_Q=100.0, **k),
        lambda m, **k: TakacsClarifier(
            "sep", m, area=100.0, height=4.0, underflow_Q=100.0,
            tss_factors=settler_tss_factors(m)[0], **k
        ),
        lambda m, **k: PrimaryClarifier("sep", m, volume=100.0, **_settling(k)),
        lambda m, **k: IdealThickener(
            "sep", m, target_tss_percent=7.0, tss_species=("XH",), **_settling(k)
        ),
        lambda m, **k: MBRUnit("sep", m, volume=100.0, conditions={"T": 293.15}, **k),
    ],
    ids=["ideal_clarifier", "clarifier", "primary_clarifier", "thickener", "mbr"],
)
def test_check_warns_about_a_particulate_a_unit_does_not_separate(make):
    """The list left out means ASM1's for a clarifier, and every particulate of
    the model for a membrane; either way a list that is whole is quiet."""
    model = aquakin.load_model("asm3_2step_anammox")
    solids = particulate_species(model)

    def warnings_of(**k):
        plant = Plant("p", time_unit="d")
        plant.add_unit(make(model, **k))
        check = plant.check()
        assert check.ok == (not check.unfed_ports)  # a warning is no error
        return check.warnings, check.summary()

    assert warnings_of(particulate_species=list(solids))[0] == []
    without = [s for s in solids if s != "XAMX"]
    (warning,), summary = warnings_of(particulate_species=without)
    assert "unit 'sep': its" in warning and "leaves out XAMX, which model" in warning
    assert f"  warning: {warning}" in summary


@pytest.mark.parametrize("name", ["asm2d", "asm3"])
def test_check_warns_about_a_solids_state_counted_with_its_parts(name):
    """A settler counts a solid with no factor as 1, and a thickener each species
    it is told to: either can add the model's own suspended solids to their parts."""
    model = aquakin.load_model(name)
    solids = list(particulate_species(model))
    state = lumped_tss_state(model)
    factors, per_model_unit = settler_tss_factors(model)
    ones = IdealThickener("t", model, target_tss_percent=7.0, settling_species=tuple(solids),
                          tss_species=tuple(solids))
    alone = IdealThickener("t", model, target_tss_percent=7.0, settling_species=tuple(solids),
                           tss_species=(state,), tss_factor=1.0)  # fmt: skip

    def warnings_of(unit):
        plant = Plant("p", time_unit="d")
        plant.add_unit(unit)
        return plant.check().warnings

    def settler(**k):
        return TakacsClarifier("s", model, area=100.0, height=4.0, underflow_Q=100.0,
                               particulate_species=solids, **k)

    [warning] = warnings_of(settler())
    assert f"unit 's': its tss_factors counts {state}, the suspended solids of model" in warning
    [warning] = warnings_of(ones)
    assert f"unit 't': its tss_species counts {state}" in warning
    given = settler(tss_factors=factors, tss_factors_per_model_unit=per_model_unit)
    assert warnings_of(given) == [] and warnings_of(alone) == []
    # As counted, the default solids are now those of the model's own state.
    C = model.default_concentrations()
    counted = sum(w * C[model.species_index[s]] for s, w in given.counted_solids()[1].items())
    assert float(counted) == pytest.approx(float(model_tss(C, model)))
    twice = sum(w * C[model.species_index[s]] for s, w in settler().counted_solids()[1].items())
    assert float(twice) > 1.9 * float(counted)


def _settling(k):
    """The same list under the name a settler that calls it so gives it."""
    return {"settling_species": tuple(k["particulate_species"])}


def test_a_membrane_or_sbr_told_nothing_separates_every_particulate():
    model = aquakin.load_model("asm3_2step_anammox")
    plant = Plant("p", time_unit="d")
    plant.add_unit(MBRUnit("mbr", model, volume=100.0, conditions={"T": 293.15}))
    phases = [SBRPhase("fill", 0.1, feed=True), SBRPhase("settle", 0.1, settle=True)]
    sbr = SBRUnit(
        "sbr", model, full_volume=100.0, conditions={"T": 293.15}, phases=phases, feed_flow=10.0, feed="batch",
        decant_flow=10.0, settling=InterfaceSettling(v_settle=10.0, area=10.0),
    )  # fmt: skip
    plant.add_unit(sbr)
    assert sbr.separated_solids() == ("particulate_species", particulate_species(model))
    assert plant.check().warnings == []


# ----- functional: arbitrary add order, same steady state (slow) ----------

@pytest.mark.slow
def test_scrambled_add_order_same_steady_state(asm1):
    """BSM1 with its units added in a scrambled order has the same dynamics as
    the plant built in order: at the reference plant's steady state (one PTC
    solve) every shuffled plant's right-hand side is zero to the solve's
    tolerance, and at the warm start (far from steady) it equals the reference
    right-hand side unit by unit. A topology changed by the add order would move
    both."""
    def bsm1(seed):
        plant = build_bsm1(asm1)
        if seed is not None:
            random.Random(seed).shuffle(plant._insertion_order)
        plant.add_influent("feed", asm1.influent(_INF, Q=BSM1_Q_AVG))
        return plant

    ref = bsm1(None)
    tol = 1e-10
    ss = ref.steady_state(y0=bsm1_warm_start(ref), tol=tol)
    assert ss.method == "ptc" and bool(ss.converged)
    ss_units = ref.states_by_unit(ss.state)
    warm_units = ref.states_by_unit(bsm1_warm_start(ref))
    d_warm_ref = ref.states_by_unit(ref.derivative(bsm1_warm_start(ref)))
    for seed in range(3):
        plant = bsm1(seed)
        y_ss = plant.initial_state(overrides=ss_units)
        # The scaled residual steady_state converges on, with its default floor.
        scaled = jnp.abs(plant.derivative(y_ss)) / jnp.maximum(jnp.abs(y_ss), 1e-6)
        assert float(jnp.max(scaled)) <= 10 * tol, seed
        d_warm = plant.states_by_unit(plant.derivative(plant.initial_state(overrides=warm_units)))
        for name, d in d_warm_ref.items():
            np.testing.assert_allclose(np.asarray(d_warm[name]), np.asarray(d),
                                       rtol=1e-8, atol=1e-8, err_msg=f"{seed} {name}")


# ----- editing a plant after a solve (fast) --------------------------------

def _add_second_tank(plant, model, **kwargs):
    """Wire a second CSTR after the plant's ``tank``."""
    plant.add_unit(CSTRUnit(name="tank2", model=model, volume=50.0,
                            input_port_names=["inlet"], conditions={"T": 293.15}, **kwargs))
    plant.connect("tank", "tank2")


def test_units_added_after_a_solve_match_a_fresh_plant(make_cstr_plant, simple_model):
    """A unit and a connection added after a solve are used by the next solve
    and by ``plant.stream``, exactly as on a plant built with them from the
    start (issue #749: the stream read raised ``KeyError: 'tank2'`` from the
    per-unit parameter cache of the first structure)."""
    t_eval = jnp.linspace(0.0, 20.0, 5)
    edited = make_cstr_plant()
    edited.solve(t_span=(0.0, 20.0), t_eval=t_eval)
    _add_second_tank(edited, simple_model)
    sol = edited.solve(t_span=(0.0, 20.0), t_eval=t_eval)

    fresh = make_cstr_plant()
    _add_second_tank(fresh, simple_model)
    ref = fresh.solve(t_span=(0.0, 20.0), t_eval=t_eval)

    np.testing.assert_allclose(np.asarray(sol.state), np.asarray(ref.state), rtol=1e-12)
    out = edited.stream(sol, "tank2.out")
    # A CSTR's outlet is its well-mixed state, at the flow it receives.
    np.testing.assert_allclose(np.asarray(out.C), np.asarray(sol.unit_state("tank2")),
                               rtol=1e-12)
    np.testing.assert_allclose(np.asarray(out.Q), 10.0, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(out.C),
                               np.asarray(fresh.stream(ref, "tank2.out").C), rtol=1e-12)


def test_closed_loop_tank_added_after_a_solve_gets_its_controller(asm1):
    """A closed-loop aerated tank added after a solve gets the DO controller the
    plant derives for it, as it would before the first solve (the one-time
    controller set-up had already run, so the solve refused the tank's
    unpublished kLa signal)."""
    def first(plant):
        plant.add_unit(CSTRUnit(name="tank", model=asm1, volume=1000.0,
                                input_port_names=["inlet"], conditions={"T": 293.15}))
        plant.add_influent("feed", asm1.influent(_INF, Q=1000.0), to="tank.inlet")

    t_eval = jnp.linspace(0.0, 0.1, 3)
    edited = Plant("edited", time_unit="d")
    first(edited)
    edited.solve(t_span=(0.0, 0.1), t_eval=t_eval)
    _add_second_tank(edited, asm1, aeration=Aeration(do_setpoint=2.0))
    sol = edited.solve(t_span=(0.0, 0.1), t_eval=t_eval)

    fresh = Plant("fresh", time_unit="d")
    first(fresh)
    _add_second_tank(fresh, asm1, aeration=Aeration(do_setpoint=2.0))
    ref = fresh.solve(t_span=(0.0, 0.1), t_eval=t_eval)
    assert "tank2_aeration" in edited.list_units()
    assert edited.list_units() == fresh.list_units()
    np.testing.assert_allclose(np.asarray(sol.state), np.asarray(ref.state), rtol=1e-12)
