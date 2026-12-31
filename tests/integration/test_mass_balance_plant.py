"""Shipped composition tables + results-level plant mass balance (#150)."""

import dataclasses
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant.balance import ComponentBalance, MassBalance
from aquakin.plant.cstr import Aeration, CSTRUnit
from aquakin.plant.plant import Plant
from aquakin.plant.streams import Stream
from aquakin.utils.balance import check_conservation
from aquakin.utils.composition import canonical_content, composition_table
from tests.helpers import held_solution

# --- shipped composition tables ---------------------------------------------

def test_composition_table_reproduces_asm_cod_continuity():
    """The shipped table closes the Gujer COD balance on every ASM model
    (ASM1's denitrification electrons leave with the untracked N2, which
    check_conservation counts as a product)."""
    for model in ("asm1", "asm2d", "asm2d_tud", "asm3", "asm3_biop"):
        net = aquakin.load_model(model)
        viol = [r for r, _, _ in check_conservation(
            net, composition_table(net), atol=1e-2, rtol=0, quantities=["COD"])]
        assert not viol, f"{model} COD: {viol}"


def test_adm1_composition_conserves_cod_and_nitrogen():
    """ADM1 conserves COD (bar the biogas gas-transfer/outflow reactions) and N
    under the shipped table -- the regression guard for the disintegration/decay
    inorganic-nitrogen terms (verified against the official BSM2 adm1_ODE)."""
    adm1 = aquakin.load_model("adm1")
    comp = composition_table(adm1)
    gas = {"transfer_h2", "transfer_ch4", "gas_outflow_h2", "gas_outflow_ch4"}
    cod = [r for r, _, _ in check_conservation(adm1, comp, atol=1e-3, rtol=0,
                                               quantities=["COD"]) if r not in gas]
    assert not cod, f"ADM1 COD imbalance: {cod}"
    # Nitrogen closes on EVERY reaction (no untracked N gas in ADM1).
    n = check_conservation(adm1, comp, atol=1e-4, rtol=0, quantities=["N"])
    assert not n, f"ADM1 N imbalance: {[(r, round(v, 5)) for r, _, v in n]}"


def test_canonical_content_unit_factors():
    """canonical_content converts to a single g-of-component basis: ASM g/m³
    (factor 1), ADM kg COD (×1000), kmol N (×14000) and kmol C (×12000)."""
    asm1 = aquakin.load_model("asm1")
    cod = canonical_content(asm1, "COD")
    assert cod[asm1.species_index["SS"]] == pytest.approx(1.0)
    assert cod[asm1.species_index["SO"]] == pytest.approx(-1.0)   # acceptor
    adm1 = aquakin.load_model("adm1")
    assert canonical_content(adm1, "COD")[adm1.species_index["S_su"]] == pytest.approx(1000.0)
    assert canonical_content(adm1, "N")[adm1.species_index["S_IN"]] == pytest.approx(14000.0)
    carbon = canonical_content(adm1, "C")
    assert carbon[adm1.species_index["S_IC"]] == pytest.approx(12000.0, rel=1e-12)
    assert carbon[adm1.species_index["X_su"]] == pytest.approx(0.0313 * 12000.0, rel=1e-12)


def test_lab_vs_electron_cod_convention():
    """electron_acceptor_cod=False (lab COD) zeroes nitrate/N2 COD; the default
    (electron equivalents) gives nitrate its -4.571 NH4-referenced COD."""
    asm1 = aquakin.load_model("asm1")
    j = asm1.species_index["SNO"]
    assert canonical_content(asm1, "COD")[j] == pytest.approx(-32.0 / 7.0, rel=1e-3)
    assert canonical_content(asm1, "COD", electron_acceptor_cod=False)[j] == 0.0


def test_composition_table_unknown_model_hints():
    class _Shim:               # a model with no shipped table
        name = "asmX"
    with pytest.raises(KeyError, match="No shipped composition table"):
        composition_table(_Shim())


# --- results-level balance ---------------------------------------------------

def _aerated_cstr_plant(net, *, Q=5000.0, T=293.15, aeration=None):
    """A single aerated ASM1 CSTR fed a constant influent (a minimal plant that
    exercises the inflow / outflow / aeration-O2 / inventory terms)."""
    plant = Plant("one", time_unit="d")
    plant.add_unit(CSTRUnit(name="tank", model=net, volume=2000.0,
                            input_port_names=["inlet"], conditions={"T": T},
                            aeration=aeration or Aeration(kla=240.0, do_sat=8.0)))
    plant.influent_endpoint = "tank.inlet"
    plant.effluent_endpoint = "tank.out"
    feed = net.influent({"SS": 200.0, "XS": 150.0, "SNH": 30.0, "SO": 0.0,
                         "SALK": 7.0}, Q=Q)
    plant.add_influent("feed", feed, to="tank.inlet")
    return plant


#: The save grid of the shared aerated tank's one-day solves (one length, so
#: they share a compiled solve).
_DAY = jnp.linspace(0.0, 1.0, 25)


@pytest.fixture(scope="module")
def aerated_cstr(asm1):
    """``(plant, steady-state result)`` of :func:`_aerated_cstr_plant` on ASM1. The
    tests solve it again from states of their own and change neither."""
    plant = _aerated_cstr_plant(asm1)
    return plant, plant.run_to_steady_state(max_time=200.0)


def test_mass_balance_closes_on_aerated_cstr(aerated_cstr):
    """At steady state a single aerated CSTR closes COD (oxygen removes it via
    aeration) and N (no gas at neutral, fully-aerobic conditions)."""
    plant, ss = aerated_cstr
    assert ss.converged
    sol = plant.solve(t_span=(0.0, 1.0), t_eval=_DAY, y0=ss.state)
    mb = plant.mass_balance(sol, components=("COD", "N"))

    assert isinstance(mb, MassBalance)
    assert isinstance(mb["COD"], ComponentBalance)
    assert mb.closed(rtol=1e-3)
    for q in ("COD", "N"):
        assert abs(mb[q].relative_imbalance) < 1e-3
    # The aeration oxygen transfer is the COD sink (positive g O2 removed).
    assert mb.gas_detail["aeration_O2"] > 0.0
    assert "closed" in mb.summary()


def test_mass_balance_counts_the_temperature_corrected_aeration():
    """With the aeration temperature correction on, away from its reference
    temperature, the balance counts the oxygen the solve transferred (the
    corrected saturation and kLa), so COD still closes at steady state."""
    net = aquakin.load_model("asm1")
    aeration = Aeration(kla=240.0, do_sat=8.0, temperature_correction=True)
    plant = _aerated_cstr_plant(net, T=283.15, aeration=aeration)
    ss = plant.run_to_steady_state(max_time=200.0)
    assert ss.converged
    sol = plant.solve(t_span=(0.0, 1.0), t_eval=jnp.linspace(0.0, 1.0, 5), y0=ss.state)
    mb = plant.mass_balance(sol, components=("COD", "N"))
    assert abs(mb["COD"].relative_imbalance) < 1e-3, mb.summary()


def test_mass_balance_closes_with_time_unit_override(aerated_cstr):
    """solve(time_unit=...) reports t in hours, but the flows are per day: the
    balance still closes and its gram totals match the native-unit solve."""
    plant, ss = aerated_cstr
    assert ss.converged
    # Perturb the start so the accumulation term is non-trivial.
    y0 = ss.state * 1.2
    sol_d = plant.solve(t_span=(0.0, 1.0), t_eval=_DAY, y0=y0)
    sol_h = plant.solve(t_span=(0.0, 24.0), t_eval=jnp.linspace(0.0, 24.0, 25), y0=y0,
                        time_unit="h")
    mb_d = plant.mass_balance(sol_d, components=("COD", "N"))
    mb_h = plant.mass_balance(sol_h, components=("COD", "N"))
    assert mb_h.window == pytest.approx((0.0, 24.0), rel=1e-6, abs=0)
    assert mb_h.closed(rtol=1e-2)
    for q in ("COD", "N"):
        assert mb_h[q].inflow == pytest.approx(mb_d[q].inflow, rel=1e-6)
        assert mb_h[q].outflow == pytest.approx(mb_d[q].outflow, rel=1e-5)
        assert mb_h[q].gas == pytest.approx(mb_d[q].gas, rel=1e-5)


def test_stateful_units_own_their_component_inventory():
    """The #505 inversion, now through the declared layout: a unit whose state
    is not one concentration vector (the layered Takács settler, the ADM1
    digester with its gas headspace) declares where each state entry is held
    (``state_layout``) and how large each compartment is
    (``compartment_volumes``), so the mass balance never reaches into private
    layout attributes. A plain CSTR declares one liquid compartment.
    """
    from aquakin.plant.digester import ADM1DigesterUnit
    from aquakin.plant.takacs import TakacsClarifier

    asm1_model = aquakin.load_model("asm1")
    cstr = CSTRUnit("c", asm1_model, 100.0, ["in"], conditions={"T": 293.15})
    assert cstr.state_layout().compartments == ("liquid",)
    assert hasattr(ADM1DigesterUnit, "_state_volume_vector")

    asm1 = aquakin.load_model("asm1")
    tak = TakacsClarifier(name="t", model=asm1, area=1000.0, height=4.0, overflow_Q=1.0)
    # per_species blanket: unit concentration of the first particulate species in
    # every layer, unit content on that species -> inventory = layer_vol·n_layers.
    layer_vol = tak.area * tak.height / tak.n_layers
    content_vec = np.zeros(asm1.n_species)
    content_vec[tak._part_indices[0]] = 1.0
    prof = np.zeros((tak.n_layers, tak._n_part))
    prof[:, 0] = 1.0
    state = np.zeros(tak.state_size)
    state[: tak._part_block_size] = prof.reshape(-1)
    assert tak.state_layout().compartments == tuple(
        f"layer{k}" for k in range(1, tak.n_layers + 1)
    )
    inv = _layout_inventory(tak, state, {"X": content_vec}, asm1.default_parameters())
    assert inv["X"] == pytest.approx(layer_vol * tak.n_layers)

    # Digester: the three gas-headspace states live in V_gas, the liquid states
    # in the liquid volume -- the layout the balance no longer hard-codes.
    adm1 = aquakin.load_model("adm1")
    dig = ADM1DigesterUnit(name="d", model=adm1, volume=3400.0)
    params = adm1.default_parameters()
    vol = dig._state_volume_vector(params)
    v_gas = float(params[adm1.param_index["V_gas"]])
    for sp in ("S_gas_h2", "S_gas_ch4", "S_gas_co2"):
        assert vol[adm1.species_index[sp]] == pytest.approx(v_gas)
    liquid_states = [i for i in range(adm1.n_species) if vol[i] != v_gas]
    assert liquid_states  # there are liquid states
    assert all(vol[i] == pytest.approx(3400.0) for i in liquid_states)
    # The layout holds the same three species in its gas compartment.
    held = {e.name: e.compartment for e in dig.state_layout().entries}
    assert sorted(n for n, c in held.items() if c == "gas") == sorted(
        ("S_gas_h2", "S_gas_ch4", "S_gas_co2")
    )


def _layout_inventory(unit, state, content, params):
    """What the mass balance reads as the unit's inventory: its declared layout
    at its compartment volumes, ``{component: amount}``."""
    from aquakin.plant.state_layout import layout_inventory

    volumes = unit.compartment_volumes(state, params)
    held = layout_inventory(unit.state_layout(), unit.model.species, state, volumes, content)
    return {q: float(v) for q, v in held.items()}


def _digester(adm1):
    from aquakin.plant.digester import ADM1DigesterUnit

    return ADM1DigesterUnit(name="digester", model=adm1, volume=3400.0,
                            conditions={"T": 308.15}, input_port_names=["feed"])


def test_digester_reacts_for_the_balance_with_cod_gas_only():
    """The digester declares ReactionBalanceUnit (not OxygenTransferUnit) with
    COD as its only gas component, and its reaction volumes put the three gas
    states at ``V_gas`` and the liquid states at the liquid volume."""
    from aquakin.plant.units import OxygenTransferUnit, ReactionBalanceUnit

    adm1 = aquakin.load_model("adm1")
    dig = _digester(adm1)
    assert isinstance(dig, ReactionBalanceUnit)
    assert not isinstance(dig, OxygenTransferUnit)
    assert dig.reaction_gas_components == frozenset({"COD"})
    params = adm1.default_parameters()
    vols = dig.reaction_volumes(dig.initial_state(), params)
    v_gas = float(params[adm1.param_index["V_gas"]])
    for sp in ("S_gas_h2", "S_gas_ch4", "S_gas_co2"):
        assert vols[adm1.species_index[sp]] == v_gas
    assert vols[adm1.species_index["S_su"]] == 3400.0


@pytest.mark.slow  # the ADM1 compile and the 21-row balance take ~20 s
def test_digester_exports_biogas_cod_and_no_nitrogen_gas():
    """In the mass balance the digester's reaction-integral COD export equals
    the biogas COD computed independently from the headspace
    (``digester_gas``), and its N gas is exactly zero."""
    adm1 = aquakin.load_model("adm1")
    dig = _digester(adm1)
    p = Plant("dig", time_unit="d")
    p.add_unit(dig)
    p.add_influent("feed", adm1.influent(Q=170.0), to="digester.feed")
    sol = p.solve(t_span=(0.0, 0.5), t_eval=np.linspace(0.0, 0.5, 21))
    mb = p.mass_balance(sol)
    assert mb["N"].gas == 0.0
    assert mb.gas_detail["aeration_O2"] == 0.0
    # Two routes to the same export: they differ only by the trapezoid sampling.
    assert mb.gas_detail["reaction_COD"] == pytest.approx(
        mb.gas_detail["biogas_COD"], rel=1e-4
    )


def test_digester_held_balance_counts_no_nitrogen_gas_and_holds_its_inventory():
    """Held at one state, the digester changes no inventory, so its accumulation
    is zero, and its inventory is each state times the volume it lives in (the
    liquid volume, ``V_gas`` for the headspace) times its content; N, which it
    does not export as gas, has no gas term at all."""
    from tests.helpers import held_solution

    adm1 = aquakin.load_model("adm1")
    dig = _digester(adm1)
    p = Plant("dig", time_unit="d")
    p.add_unit(dig)
    p.add_influent("feed", adm1.influent(Q=170.0), to="digester.feed")
    sol = held_solution(p, 5, t_end=0.5)
    mb = p.mass_balance(sol, components=("COD", "N"))
    assert mb["N"].gas == 0.0
    assert mb["COD"].accumulation_by_unit["digester"] == 0.0

    params = adm1.default_parameters()
    state = np.asarray(dig.initial_state())
    cod = np.asarray(canonical_content(adm1, "COD", electron_acceptor_cod=False, params=params))
    vol = np.full(adm1.n_species, 3400.0)
    for sp in ("S_gas_h2", "S_gas_ch4", "S_gas_co2"):
        vol[adm1.species_index[sp]] = float(params[adm1.param_index["V_gas"]])
    assert dig.state_layout().compartments == ("liquid", "gas")
    inventory = _layout_inventory(dig, state, {"COD": cod}, params)["COD"]
    assert inventory == pytest.approx(float(np.sum(state * vol * cod)), rel=1e-12)


def test_unit_capabilities_for_the_gas_term():
    """Every kinetic unit declares ReactionBalanceUnit and every aerating one
    OxygenTransferUnit (the SBR included); a non-reactive unit declares neither,
    so the balance needs no attribute probe."""
    from aquakin.plant import IFASUnit, InterfaceSettling, MBRUnit, SBRPhase, SBRUnit
    from aquakin.plant.mixer import MixerUnit
    from aquakin.plant.units import OxygenTransferUnit, ReactionBalanceUnit

    asm1 = aquakin.load_model("asm1")
    T = {"T": 293.15}
    units = [
        CSTRUnit("c", asm1, volume=100.0, input_port_names=["in"], conditions=T),
        MBRUnit("m", asm1, volume=100.0, conditions=T),
        IFASUnit(name="i", model=asm1, volume=100.0, input_port_names=["in"],
                 specific_surface_area=500.0, fill_fraction=0.4,
                 biofilm_thickness=5e-4, n_layers=2, conditions=T),
        SBRUnit("s", asm1, [SBRPhase("react", 1.0, kla=10.0)], full_volume=100.0,
                feed_flow=None, decant_flow=0.0, feed="continuous",
                settling=InterfaceSettling(v_settle=1.0, area=1.0), conditions=T),
    ]
    for u in units:
        assert isinstance(u, ReactionBalanceUnit), u.name
        assert isinstance(u, OxygenTransferUnit), u.name
        assert u.reaction_gas_components == frozenset({"COD", "N"})
    mixer = MixerUnit("x", ["a", "b"], asm1)
    assert not isinstance(mixer, ReactionBalanceUnit)
    assert not isinstance(mixer, OxygenTransferUnit)


def test_mass_balance_default_ports_are_influents_and_dangling_outputs(aerated_cstr):
    plant, _ = aerated_cstr
    sol = plant.solve(t_span=(0.0, 1.0), t_eval=_DAY)
    mb = plant.mass_balance(sol, components=("COD",))
    assert mb.influent_ports == ["feed"]
    assert mb.effluent_ports == plant.check().dangling_outputs   # ["tank.out"]



def _anoxic_cstr_plant(T_feed, temperature_model=None):
    """A single anoxic BSM2-ASM1 CSTR (static ``T`` 293.15 K) fed nitrate and
    biomass at ``T_feed``, so denitrification makes N2 at a temperature-
    dependent rate (the BSM2 ASM1 carries Arrhenius corrections)."""
    from aquakin.plant.bsm.bsm2 import bsm2_asm1_model
    from aquakin.plant.influent import InfluentSeries

    net = bsm2_asm1_model()
    plant = Plant("anoxic", time_unit="d")
    plant.add_unit(CSTRUnit(name="tank", model=net, volume=1000.0,
                            input_port_names=["inlet"], conditions={"T": 293.15},
                            aeration=Aeration(kla=0.0)))
    feed = InfluentSeries.constant(net, SS=200.0, XS=100.0, XB_H=1500.0, SNO=20.0,
                                   SNH=25.0, SALK=7.0, Q=1000.0, T=T_feed)
    plant.add_influent("feed", feed, to="tank.inlet")
    if temperature_model is not None:
        plant.set_temperature_model(temperature_model)
    return plant


@pytest.mark.parametrize("heat_balance", [False, True], ids=["algebraic", "heat_balance"])
def test_mass_balance_reacts_at_the_operating_temperature(heat_balance):
    """The balance's reaction integral (the denitrification N2 and the COD it
    oxidizes) must run at the temperature the solve ran the kinetics at: the
    flow-weighted inlet temperature under the algebraic model, the tank's own
    lagged temperature state under a heat balance -- not the unit's static
    ``T``. With the feed 10 K below the static ``T`` the static evaluation
    misses N by ~14% (algebraic) and ~1.4% (heat balance, whose tank cools
    only ~4 K over the window) (#724)."""
    tm = aquakin.HeatBalanceTemperature() if heat_balance else None
    plant = _anoxic_cstr_plant(283.15, tm)
    sol = plant.solve(t_span=(0.0, 0.5), t_eval=jnp.linspace(0.0, 0.5, 401))
    mb = plant.mass_balance(sol, components=("COD", "N"))
    # Denitrification really happens, so the N gas term is being tested.
    assert mb.gas_detail["denitrification_N2"] > 0.1 * mb["N"].inflow
    # The gas integrals are trapezoids over the saved points across the
    # start-up transient: with the feed at the static T the residual is ~2e-3
    # on 201 points and ~1e-4 on 801, so 401 points closes well inside 2e-3.
    for q in ("COD", "N"):
        assert abs(mb[q].relative_imbalance) < 2e-3, (q, mb[q].relative_imbalance)


def test_mass_balance_of_a_plant_without_reactions_has_no_gas():
    """A storage tank reacts nothing and aerates nothing: the gas terms are
    exactly zero and the inflow splits into outflow plus accumulation."""
    from aquakin.plant.storage import StorageTank

    net = aquakin.load_model("asm1")
    plant = Plant("store", time_unit="d")
    plant.add_unit(StorageTank(name="store", model=net, volume=160.0, output_flow=50.0))
    plant.add_influent("feed", net.influent({"SS": 60.0, "SNH": 20.0}, Q=100.0), to="store.in")
    sol = plant.solve(t_span=(0.0, 0.5), t_eval=jnp.linspace(0.0, 0.5, 101))
    mb = plant.mass_balance(sol, components=("COD", "N"))
    for q in ("COD", "N"):
        assert mb[q].gas == 0.0
        # The default start inventory dilutes out: accumulation is exercised.
        assert abs(mb[q].accumulation) > 0.1 * mb[q].inflow
        # Trapezoid flux integrals over the dilution transient on 101 points.
        assert abs(mb[q].relative_imbalance) < 1e-4, (q, mb[q].relative_imbalance)


# The whole-plant balances below start from the shipped warm start rather than
# a steady state: the balance carries the accumulation term, so it closes over
# any window. The window opens one day in, after the fast transients away from
# the warm start (hours long) have passed: the gas and flux integrals are
# trapezoids over the saved points, accurate only where the trajectory is
# smooth on the save grid (from t = 0 on the same grids BSM1 misses COD by
# ~50%, and still ~2% on 201 points). Over the window the plant
# inventory is still moving (BSM1: accumulation ~28% of the COD inflow), so
# the accumulation bookkeeping is exercised, not just in = out + gas.
_BSM_WINDOW = (1.0, 3.0)


@pytest.mark.slow
def test_mass_balance_closes_on_bsm1_from_warm_start():
    """The full BSM1 plant closes COD and N to 1e-4 over a window in which its
    inventory is still changing (single-model water line: no digester gas
    phase)."""
    from aquakin.plant.bsm import bsm1_warm_start, build_bsm1

    net = aquakin.load_model("asm1")
    # The ideal clarifier: the lumped Takács settler values its blanket's
    # nitrogen at the default solids composition, so it closes N to 1e-4 only
    # at steady state (the next test).
    plant = build_bsm1(model=net, use_takacs=False)
    feed = net.influent({"SS": 69.5, "XS": 202.32, "XB_H": 28.17, "SNH": 31.56,
                         "SND": 6.95, "XND": 10.59, "SI": 30.0, "XI": 51.2,
                         "SALK": 7.0}, Q=18446.0)
    plant.add_influent("feed", feed, to="inlet_mix.fresh")
    sol = plant.solve(t_span=(0.0, _BSM_WINDOW[1]), t_eval=jnp.linspace(*_BSM_WINDOW, 33),
                      y0=jnp.asarray(bsm1_warm_start(plant)))
    mb = plant.mass_balance(sol, components=("COD", "N"))
    assert abs(mb["COD"].relative_imbalance) < 1e-4
    assert abs(mb["N"].relative_imbalance) < 1e-4


@pytest.mark.slow
def test_mass_balance_closes_on_bsm1_takacs_lumped_settler():
    """The BSM1 plant with the layered Takács settler closes COD and N at
    steady state. ``build_bsm1(use_takacs=True)`` defaults to the reference
    ``settler1dv4``'s form (``composition_mode="lumped_tss"``, soluble holdup),
    whose head block is one TSS value per layer rather than per species -- the
    regression guard for the lumped-settler branch of the settler's declared
    layout (one TSS entry per layer, carrying the particulates). This one stays at steady state: the lumped blanket's N inventory
    assumes the model-default solids composition, so it is exact only where
    the blanket does not accumulate."""
    from aquakin.plant.bsm import bsm1_warm_start, build_bsm1

    net = aquakin.load_model("asm1")
    plant = build_bsm1(model=net, use_takacs=True)
    cl = plant.units["clarifier"]
    assert cl.composition_mode == "lumped_tss" and cl.soluble_holdup is True
    feed = net.influent({"SS": 69.5, "XS": 202.32, "XB_H": 28.17, "SNH": 31.56,
                         "SND": 6.95, "XND": 10.59, "SI": 30.0, "XI": 51.2,
                         "SALK": 7.0}, Q=18446.0)
    plant.add_influent("feed", feed, to="inlet_mix.fresh")
    ss = plant.run_to_steady_state(y0=jnp.asarray(bsm1_warm_start(plant)),
                                   max_time=200.0)
    sol = plant.solve(t_span=(0.0, 2.0), t_eval=jnp.linspace(0.0, 2.0, 9),
                      y0=ss.state)
    mb = plant.mass_balance(sol, components=("COD", "N"))
    assert abs(mb["COD"].relative_imbalance) < 1e-4
    assert abs(mb["N"].relative_imbalance) < 1e-4


@pytest.mark.slow
def test_mass_balance_closes_on_bsm2_from_warm_start():
    """The two-model BSM2 plant (ASM1 water line + ADM1 digester, biogas, the
    reject recycle) closes COD and N to <0.5% over a window from the warm start
    -- the digester biogas falls out of the reaction integral and the
    cross-model inventories sum on the canonical g basis."""
    from aquakin.plant.bsm import (
        bsm2_constant_influent,
        bsm2_parameters,
        bsm2_warm_start,
        build_bsm2,
    )

    asm1 = aquakin.load_model("asm1")
    adm1 = aquakin.load_model("adm1")
    plant = build_bsm2(asm1_model=asm1, adm1_model=adm1)
    plant.add_influent("feed", bsm2_constant_influent(asm1))
    params = bsm2_parameters(asm1, adm1)
    sol = plant.solve(t_span=(0.0, _BSM_WINDOW[1]), t_eval=jnp.linspace(*_BSM_WINDOW, 9),
                      params=params, y0=jnp.asarray(bsm2_warm_start(plant)))
    mb = plant.mass_balance(sol, components=("COD", "N"), params=params)
    assert abs(mb["COD"].relative_imbalance) < 5e-3
    assert abs(mb["N"].relative_imbalance) < 5e-3


@pytest.mark.slow
def test_mass_balance_closes_on_bsm2_with_moved_nitrogen_contents():
    """The ASM1 <-> ADM1 interfaces read their nitrogen contents from the run's
    parameters, so a BSM2 run with the protein, composite, biomass and inert
    contents all moved from their defaults still closes N to the same <0.5% as
    the default run. With contents fixed in the interfaces, the digester would
    release the moved protein and biomass nitrogen that the interface never fed
    it. The ASM1 and ADM1 inert contents move together, since inerts pass
    between the models with their COD unchanged."""
    from aquakin.plant.bsm import (
        bsm2_constant_influent,
        bsm2_parameters,
        bsm2_warm_start,
        build_bsm2,
    )

    asm1 = aquakin.load_model("asm1")
    adm1 = aquakin.load_model("adm1")
    plant = build_bsm2(asm1_model=asm1, adm1_model=adm1)
    plant.add_influent("feed", bsm2_constant_influent(asm1))
    params = bsm2_parameters(asm1, adm1)
    moved = {"asm1.i_XB": 0.9, "asm1.i_XP": 1.1, "adm1.N_aa": 1.3, "adm1.N_bac": 1.2,
             "adm1.N_xc": 0.8, "adm1.N_I": 1.1}
    for name, factor in moved.items():
        params = params.at[plant.parameter_index(name)].multiply(factor)
    sol = plant.solve(t_span=(0.0, _BSM_WINDOW[1]), t_eval=jnp.linspace(*_BSM_WINDOW, 9),
                      params=params, y0=jnp.asarray(bsm2_warm_start(plant)))
    mb = plant.mass_balance(sol, components=("COD", "N"), params=params)
    assert abs(mb["N"].relative_imbalance) < 5e-3


def test_mass_balance_breaks_each_total_down_by_where_it_happens():
    """Each total is the sum of its breakdown, in order (so bit for bit), and
    each part is the right one: the dosed reagent's COD is its flow times its
    content, a split divides the outflow by its ratio, and a perturbed tank
    holds the accumulation it lost."""
    from aquakin.plant import DosingUnit, Reagent
    from aquakin.plant.influent import InfluentSeries
    from aquakin.plant.mixer import RatioSplitter

    net = aquakin.load_model("asm1")
    plant = Plant("two", time_unit="d")
    plant.add_unit(DosingUnit("carbon", Reagent.from_species(net, SS=4e5), flow=2.0))
    for name, ports in (("first", ["in"]), ("second", ["in", "side"])):
        plant.add_unit(CSTRUnit(name=name, model=net, volume=1000.0, input_port_names=ports,
                                conditions={"T": 293.15},
                                aeration=Aeration(kla=240.0, do_sat=8.0)))
    plant.add_unit(RatioSplitter(name="split", model=net,
                                 output_port_ratios={"waste": 0.25, "effluent": 0.75}))
    plant.add_influent("feed", InfluentSeries.constant(net, SS=60.0, SNH=20.0, Q=1000.0),
                       to="carbon.in")
    plant.add_influent("side", InfluentSeries.constant(net, XS=100.0, SNH=10.0, Q=500.0),
                       to="second.side")
    plant.connect("carbon", "first")
    plant.connect("first", "second.in")
    plant.connect("second", "split")
    y0 = plant.initial_state()
    sol = plant.solve(t_span=(0.0, 0.5), t_eval=jnp.linspace(0.0, 0.5, 41), y0=y0)
    mb = plant.mass_balance(sol, components=("COD", "N"))

    for q in ("COD", "N"):
        c = mb[q]
        assert list(c.inflow_by_source) == ["feed", "side", "carbon"]
        assert sorted(c.outflow_by_outlet) == ["split.effluent", "split.waste"]
        assert sorted(c.accumulation_by_unit) == ["first", "second"]
        assert c.inflow == sum(c.inflow_by_source.values())
        assert c.outflow == sum(c.outflow_by_outlet.values())
        assert c.accumulation == sum(c.accumulation_by_unit.values())
        assert c.outflow_by_outlet["split.waste"] == pytest.approx(
            c.outflow_by_outlet["split.effluent"] / 3.0, rel=1e-9)
    cod = mb["COD"]
    assert cod.inflow_by_source["carbon"] == pytest.approx(2.0 * 4e5 * 0.5, rel=1e-9)
    assert cod.inflow_by_source["feed"] == pytest.approx(1000.0 * 60.0 * 0.5, rel=1e-9)
    assert cod.inflow_by_source["side"] == pytest.approx(500.0 * 100.0 * 0.5, rel=1e-9)
    assert mb["N"].inflow_by_source["carbon"] == 0.0
    # each tank's part is its own inventory change
    for unit in ("first", "second"):
        assert cod.accumulation_by_unit[unit] != 0.0


def test_mass_balance_evaluates_each_series_once_over_many_save_times(asm1, monkeypatch):
    """The influent, the dose signal and the reaction volumes are each evaluated
    over the whole time grid at once, a fixed number of calls whatever the
    number of save times (a loop with one call per save time took minutes on a
    long run saved every 15 min). The terms are still the trapezoid integrals of
    the interpolated influent, the dose rebuilt at each saved state, and the
    aeration and reaction terms times the tank volume."""
    from aquakin.plant.balance import oxygen_transfer_history, unit_terms
    from aquakin.plant.compiled import CompiledPlant
    from aquakin.plant.influent import InfluentSeries
    from tests.helpers import count_calls, dosed_tank_plant, held_solution

    plant, ts, Q, C = dosed_tank_plant(asm1)
    counted = [count_calls(monkeypatch, owner, name) for owner, name in (
        (InfluentSeries, "at"), (CompiledPlant, "signals_at"), (CSTRUnit, "reaction_volumes"))]
    plant.mass_balance(held_solution(plant, 20), effluent_ports=["tank.out"])
    short = [len(calls) for calls in counted]
    for calls in counted:
        calls.clear()
    sol = held_solution(plant, 200)
    mb = plant.mass_balance(sol, effluent_ports=["tank.out"])
    assert [len(calls) for calls in counted] == short
    assert all(short)  # each was read, so the counts above are of something

    params = plant.default_parameters()
    tn = np.asarray(sol.t_native)
    cod = np.asarray(canonical_content(asm1, "COD", electron_acceptor_cod=False,
                                       params=plant._params_for_unit("tank", params)))
    Q_t = np.interp(tn, ts, Q)
    C_t = np.stack([np.interp(tn, ts, C[:, j]) for j in range(C.shape[1])], axis=1)
    np.testing.assert_allclose(mb["COD"].inflow_by_source["feed"],
                               np.trapezoid(Q_t * (C_t @ cod), tn), rtol=1e-12)
    dose = plant.units["carbon"]
    dose_params = plant._params_for_unit("carbon", params)
    Q_dose = [float(dose.dose_flow(plant.signals_at(ti, row, params), dose_params))
              for ti, row in zip(tn, sol.state, strict=True)]
    np.testing.assert_allclose(
        mb["COD"].inflow_by_source["carbon"],
        np.trapezoid(np.asarray(Q_dose) * float(np.asarray(dose.reagent.composition) @ cod), tn),
        rtol=1e-12)
    V = np.full(asm1.n_species, 1000.0)
    oxygen = np.asarray(oxygen_transfer_history(plant, sol, params, ["tank"])["tank"][0])
    np.testing.assert_allclose(mb.gas_detail["aeration_O2"], np.trapezoid(oxygen @ V, tn),
                               rtol=1e-12)
    react = np.asarray(unit_terms(plant, sol, params, ["tank"],
                                  lambda u, t, s, i, sig, p: u.reaction_term(s, i, p, sig))["tank"])
    np.testing.assert_allclose(mb.gas_detail["reaction_COD"],
                               -np.trapezoid(react @ (cod * V), tn), rtol=1e-12)


# --- what the closure cannot show (#1325) -----------------------------------

_FEED = {"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,
         "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}


@pytest.fixture(scope="module")
def overyielding_asm1(tmp_path_factory):
    """ASM1 with heterotrophic aerobic growth yielding 1.5 g biomass COD where
    the substrate gives 1: it creates COD and nitrogen."""
    text = (Path(aquakin.__file__).parent / "models" / "asm1.yaml").read_text()
    stoich = '- name: aerobic_growth_heterotrophs\n'
    head, tail = text.split(stoich)
    growth = '      XB_H:  1.0\n'
    text = head + stoich + tail.replace(growth, growth.replace("1.0", "1.5"), 1)
    text = text.replace(
        "name: asm1\n", "name: asm1_overyielding\n", 1
    )
    path = tmp_path_factory.mktemp("models") / "asm1_overyielding.yaml"
    path.write_text(text)
    return aquakin.load_model_from_file(path)


def _aerated_tank(model):
    p = Plant("p", time_unit="d")
    p.add_unit(CSTRUnit(name="tank", model=model, volume=1000.0, input_port_names=["inlet"],
                        conditions={"T": 293.15}, aeration=Aeration(kla=120.0, do_sat=8.0)))
    p.add_influent("feed", model.influent(_FEED, Q=1000.0), to="tank.inlet")
    return p


@pytest.fixture(scope="module")
def aerated_tank_run(asm1):
    """``(plant, solution)`` of :func:`_aerated_tank` on ASM1 over two days,
    saved every 0.05 d. The tests read the solution or solve the plant again."""
    plant = _aerated_tank(asm1)
    return plant, plant.solve(t_span=(0.0, 2.0), t_eval=jnp.linspace(0.0, 2.0, 41))


def test_a_model_that_creates_mass_is_named_in_the_balance(aerated_tank_run, overyielding_asm1):
    """The gas term is what the reactions remove, so a reaction that creates
    COD and N is booked as gas and the closure stays at sampling noise (the
    broken model closes as well as ASM1). The notes now name the reaction per
    component, and the negative N gas term (N created, not released as N2)."""
    t_eval = jnp.linspace(0.0, 2.0, 41)
    good_plant, good_sol = aerated_tank_run
    good = good_plant.mass_balance(good_sol)
    assert all(good[q].notes == [] for q in ("COD", "N", "P"))
    assert good["N"].gas > 0.0

    broken_plant = _aerated_tank(overyielding_asm1)
    broken = broken_plant.mass_balance(broken_plant.solve(t_span=(0.0, 2.0), t_eval=t_eval))
    reaction = "model 'asm1_overyielding' reaction 'aerobic_growth_heterotrophs'"
    assert broken["COD"].notes[0] == (
        f"{reaction} does not conserve COD (residual 0.5 per unit rate): the gas term books "
        "what it creates or destroys, so the closure cannot show it."
    )
    assert broken["N"].notes[0].startswith(f"{reaction} does not conserve N (residual 0.043")
    assert broken["N"].gas < 0.0
    assert broken["N"].notes[1] == (
        f"the N gas term is negative ({broken['N'].gas:.4g} g): the reactions created N "
        "rather than releasing it, which a conserving model does not."
    )
    assert broken["P"].notes == []
    assert "note (N): the N gas term is negative" in broken.summary()


def test_a_balance_over_one_saved_point_is_refused_and_its_advice_closes(aerated_tank_run):
    """A one-point solution (a run_to_steady_state result) gave in = out = gas =
    accumulation = 0 and closed() True. It is refused; solving over a window
    from its state, as the message says, balances to the sampling error."""
    plant, sol = aerated_tank_run
    point = dataclasses.replace(sol, t=sol.t[-1:], state=sol.state[-1:])
    with pytest.raises(ValueError, match=r"has 1 saved time\(s\) spanning t = 2 to 2.*"
                                         r"plant\.solve\(t_span=\(0, 1\), "
                                         r"y0=solution\.state\[-1\]\)"):
        plant.mass_balance(point)
    window = plant.solve(t_span=(0, 1), y0=point.state[-1], t_eval=jnp.linspace(0.0, 1.0, 101))
    mb = plant.mass_balance(window)
    assert mb["COD"].inflow == pytest.approx(1000.0 * 1.0 * sum(
        v for k, v in _FEED.items() if k in ("SI", "SS", "XI", "XS", "XB_H")), rel=1e-9)
    # Trapezoid gas integrals over a 0.01 d grid of a slow transient.
    assert mb.closed(rtol=1e-3)



def test_digester_effluent_carries_the_liquid_and_none_of_the_headspace(adm1):
    """Regression for #1594: the headspace gas leaves as biogas, not with the
    liquid, so the digester's effluent stream carries the liquid states as they
    are and zero of the three gas states. Before the fix it carried the
    headspace concentrations at the liquid flow, which a boundary balance
    counted as outflow (an 8 % COD imbalance on a lone digester)."""
    dig = _digester(adm1)
    state = dig.initial_state() + 0.5                 # every state, the gas ones too, > 0
    feed = {"feed": Stream(Q=jnp.asarray(170.0), C=adm1.default_concentrations(), model=adm1)}
    out = dig.compute_outputs(jnp.asarray(0.0), state, feed, adm1.default_parameters())
    C = np.asarray(out["effluent"].C)
    gas = [adm1.species_index[sp] for sp in ("S_gas_h2", "S_gas_ch4", "S_gas_co2")]
    liquid = np.setdiff1d(np.arange(adm1.n_species), gas)
    np.testing.assert_array_equal(C[gas], 0.0)
    np.testing.assert_array_equal(C[liquid], np.asarray(state)[liquid])
    assert float(out["effluent"].Q) == 170.0


@pytest.mark.slow  # the ADM1 compile and solve take ~25 s
def test_a_digester_whose_effluent_leaves_the_plant_closes_its_cod_balance(adm1):
    """A lone digester's effluent is a plant boundary: its COD balance closes to
    the sampling of the gas integral, fed the model's default composition, gas
    states included (8.4e-2 before #1594 on an empty feed, the headspace counted
    as liquid outflow; 7.3e-2 at 20000 m3/d with the feed's gas counted as
    inflow)."""
    p = Plant("dig", time_unit="d")
    p.add_unit(_digester(adm1))
    p.add_influent("feed", adm1.influent(base="defaults", Q=170.0), to="digester.feed")
    sol = p.solve(t_span=(0.0, 5.0), t_eval=np.linspace(0.0, 5.0, 201))
    assert abs(p.mass_balance(sol)["COD"].relative_imbalance) < 1e-3


def test_an_sbr_balance_converges_with_its_sampling_across_the_phase_switches(
    make_small_sbr_plant,
):
    """Regression for #1594: the decant flow steps at each phase switch, and a
    trapezoid across the step books half the jump over the interval it falls in,
    so the balance leaked 2.7 % saved every 1 s and 1.4 % every 0.5 s (first
    order in the spacing) though the solve conserves COD. Split at the switches,
    the leak is that of a smooth trapezoid: 1.1e-3 and 2.8e-4, a quarter for
    half the spacing."""
    plant = make_small_sbr_plant("continuous")
    # Ten cycles saved every 0.5 s; every other save is the run saved every 1 s.
    sol = plant.solve(t_span=(0.0, 270.0), t_eval=jnp.linspace(0.0, 270.0, 541),
                      rtol=1e-9, atol=1e-11)

    def imbalance(sol):
        return plant.mass_balance(sol, components=("COD",))["COD"].relative_imbalance

    fine = imbalance(sol)
    coarse = imbalance(dataclasses.replace(sol, t=sol.t[::2], state=sol.state[::2]))
    assert abs(coarse) < 2e-3
    assert abs(fine) < 5e-4
    assert abs(fine) / abs(coarse) == pytest.approx(0.25, abs=0.05)


def test_the_balance_splits_its_integrals_at_each_phase_switch(make_small_sbr_plant, asm1):
    """The balance integrates over the saved times plus a point either side of
    each switch in the window, the state there the one the solve stopped with,
    or interpolated for a solution that did not record it; a switch on the first or last save (a cycle starts at 0 and 27) gets the
    point inside the window. The first and last saved states, which the
    accumulation reads, are kept. A plant without switches is integrated over
    its own saves."""
    from aquakin.plant.phase_switches import SWITCH_OFFSET, split_at_switches

    plant = make_small_sbr_plant("continuous")
    sol = plant.solve(t_span=(0.0, 27.0), t_eval=jnp.linspace(0.0, 27.0, 4), rtol=1e-8)
    split = split_at_switches(plant, sol)
    assert split_at_switches(plant, split) is split
    switches = np.asarray([5.0, 15.0, 20.0, 25.0])
    d = SWITCH_OFFSET * 27.0
    ends = np.asarray([d, 27.0 - d])
    expected_t = np.sort(
        np.concatenate([np.linspace(0.0, 27.0, 4), switches - d, switches + d, ends])
    )
    np.testing.assert_allclose(np.asarray(split.t), expected_t, rtol=1e-15)
    t, S = np.asarray(sol.t), np.asarray(sol.state)
    at = np.searchsorted(np.asarray(split.t), switches + d)
    np.testing.assert_allclose(np.asarray(sol.switch_states.t), [*switches, 27.0], rtol=1e-12)
    for rows, states in ((at, "after"), (at - 1, "before")):
        np.testing.assert_array_equal(np.asarray(split.state)[rows],
                                      np.asarray(getattr(sol.switch_states, states))[:-1])
    unrecorded = split_at_switches(plant, dataclasses.replace(sol, switch_states=None))
    for k in (0, S.shape[1] - 1):
        np.testing.assert_allclose(np.asarray(unrecorded.state)[at, k],
                                   np.interp(switches + d, t, S[:, k]), rtol=1e-12)
    np.testing.assert_array_equal(np.asarray(split.state)[[0, -1]], S[[0, -1]])

    cstr = Plant("tank", time_unit="d")
    cstr.add_unit(CSTRUnit("tank", asm1, 1000.0, ["inlet"],
                           conditions={"T": 293.15}))
    assert split_at_switches(cstr, sol) is sol


def _delayed_tank(asm1, with_delay):
    """A 500 m³ ASM1 tank fed 20 000 m³/d at the model defaults, behind a
    0.01 d hydraulic delay (started empty: the default ``initial_flow`` of 0)
    or fed directly."""
    from aquakin.plant.delay import HydraulicDelayUnit

    plant = Plant("lagged", time_unit="d")
    plant.add_unit(CSTRUnit(name="tank", model=asm1, volume=500.0,
                            input_port_names=["inlet"], conditions={"T": 293.15}))
    to = "tank.inlet"
    if with_delay:
        plant.add_unit(HydraulicDelayUnit(name="lag", model=asm1, tau=0.01))
        plant.connect("lag.out", "tank.inlet")
        to = "lag.in"
    defaults = dict(zip(asm1.species, map(float, asm1.default_concentrations()), strict=True))
    plant.add_influent("feed", asm1.influent(defaults, Q=20000.0), to=to)
    return plant


@pytest.fixture(scope="module")
def delayed_tank_balance(asm1):
    """``{with_delay: (plant, solution)}`` solved over one day, 401 points."""
    runs = {}
    for with_delay in (True, False):
        plant = _delayed_tank(asm1, with_delay)
        runs[with_delay] = (plant, plant.solve(t_span=(0.0, 1.0),
                                               t_eval=jnp.linspace(0.0, 1.0, 401)))
    return runs


def test_hydraulic_delay_holds_tau_times_its_load(asm1, delayed_tank_balance):
    """The delay's outflow is its held load L, so it holds tau·L in transit:
    its accumulation is tau·L(t1)·content (it starts empty), at the run's
    ``"lag.tau"``, not the built value (#1615)."""
    plant, sol = delayed_tank_balance[True]
    content = np.asarray(canonical_content(asm1, "COD", electron_acceptor_cod=False))
    start, size = plant._state_layout["lag"]
    loads = np.asarray(sol.state[-1][start : start + size - 1])
    mb = plant.mass_balance(sol, components=("COD",))
    expected = 0.01 * float(np.dot(loads, content))
    assert expected > 1e5  # the lag holds a real amount of COD
    assert mb["COD"].accumulation_by_unit["lag"] == pytest.approx(expected, rel=1e-12)

    params = plant.default_parameters().at[plant.parameter_index("lag.tau")].set(0.02)
    sol2 = plant.solve(t_span=(0.0, 1.0), t_eval=sol.t, params=params)
    loads2 = np.asarray(sol2.state[-1][start : start + size - 1])
    mb2 = plant.mass_balance(sol2, components=("COD",))
    assert mb2["COD"].accumulation_by_unit["lag"] == pytest.approx(
        0.02 * float(np.dot(loads2, content)), rel=1e-12)


def test_mass_balance_closes_with_a_hydraulic_delay(delayed_tank_balance):
    """With the delay's inventory counted, the plant closes as the same plant
    without it does: to the trapezoid error of the 0.0025 d grid over the
    start-up transient (both ~1e-5), where the missing tau·L left 1e-2 (#1615)."""
    for with_delay in (True, False):
        plant, sol = delayed_tank_balance[with_delay]
        mb = plant.mass_balance(sol, components=("COD",))
        assert abs(mb["COD"].relative_imbalance) < 1e-4, (with_delay, mb.summary())


def test_a_feed_brings_in_none_of_its_gas_phase_species(adm1):
    """Regression for #1594: the digester takes no gas from its feed, so the gas
    states a feed of the model's defaults carries are no inflow. Over one day at
    a constant 170 m3/d the COD brought in is the liquid species' content times
    the flow; before the fix it included the S_gas_* states (7.9 % more)."""
    from aquakin.plant.results import PlantSolution

    p = Plant("dig", time_unit="d")
    p.add_unit(_digester(adm1))
    feed = adm1.influent(base="defaults", Q=170.0)
    p.add_influent("feed", feed, to="digester.feed")
    y0 = p.initial_state()
    sol = PlantSolution(t=jnp.asarray([0.0, 1.0]), state=jnp.stack([y0, y0]), plant=p)
    inflow = p.mass_balance(sol, components=("COD",), params=p.default_parameters())["COD"].inflow
    cod = np.asarray(canonical_content(adm1, "COD", electron_acceptor_cod=False))
    C = np.asarray(feed.C)[0]
    gas = np.isin(adm1.species, ["S_gas_h2", "S_gas_ch4", "S_gas_co2"])
    assert C[gas] @ cod[gas] > 0.0                    # the feed does carry gas
    assert inflow == pytest.approx(170.0 * float(C[~gas] @ cod[~gas]), rel=1e-12)


def test_an_integrated_balance_brings_in_none_of_a_feeds_gas_phase(adm1):
    """The same feed solved with ``balance=True``: the flux the solve integrates
    is read with the gas phase left out too, so one day at 170 m3/d brings in
    the liquid species' COD times the flow, and none of the S_gas_* states."""
    p = Plant("dig", time_unit="d")
    p.add_unit(_digester(adm1))
    feed = adm1.influent(base="defaults", Q=170.0)
    p.add_influent("feed", feed, to="digester.feed")
    sol = p.solve(t_span=(0.0, 1.0), t_eval=jnp.asarray([0.0, 1.0]), balance=True)
    inflow = p.mass_balance(sol, components=("COD",))["COD"].inflow
    cod = np.asarray(canonical_content(adm1, "COD", electron_acceptor_cod=False))
    C = np.asarray(feed.C)[0]
    gas = np.isin(adm1.species, ["S_gas_h2", "S_gas_ch4", "S_gas_co2"])
    assert inflow == pytest.approx(170.0 * float(C[~gas] @ cod[~gas]), rel=1e-12)


def test_an_integrated_balance_counts_what_a_digester_moves_into_its_gas_phase(adm1):
    """What the reactions of an ADM1 digester leave in its gas-phase states is part
    of its reaction term, unlike a stream's: the COD balance integrated by the
    solve then closes to round-off. Without it the balance is off by 0.5 %, which
    the 1 % of ``closed()`` lets through."""
    p = Plant("dig", time_unit="d")
    p.add_unit(_digester(adm1))
    p.add_influent("feed", adm1.influent(base="defaults", Q=170.0), to="digester.feed")
    sol = p.solve(t_span=(0.0, 1.0), t_eval=jnp.asarray([0.0, 1.0]), balance=True)
    cod = p.mass_balance(sol, components=("COD",))["COD"]
    assert cod.gas > 0.3 * cod.inflow
    assert cod.relative_imbalance == pytest.approx(0.0, abs=1e-9)


def test_a_controlled_last_tank_still_has_its_outflow_in_the_balance():
    """The oxygen controller's sensor reads ``tank.out`` through a connection, which
    takes no water: the outlet is still where the plant's flow leaves, so N closes at
    steady state and a run saves the stream."""
    from aquakin.plant.saved.saving import plant_outlets

    plant = _aerated_cstr_plant(aquakin.load_model("asm1"), aeration=Aeration(do_setpoint=2.0))
    ss = plant.run_to_steady_state(max_time=200.0)
    assert ss.converged
    assert [(c.from_unit, c.to_unit) for c in plant.connections] == [
        (None, "tank"), ("tank", "tank_aeration"),
    ]  # fmt: skip
    assert plant.check().dangling_outputs == plant_outlets(plant) == ["tank.out"]
    sol = plant.solve(t_span=(0.0, 1.0), t_eval=jnp.linspace(0.0, 1.0, 5), y0=ss.state)
    n = plant.mass_balance(sol, components=("N",))["N"]
    assert n.outflow == pytest.approx(n.inflow, rel=1e-3)
    assert abs(n.imbalance) < 1e-3 * n.inflow
    assert not any("outlet" in note for note in n.notes)


def test_a_balance_without_an_outlet_says_so(aerated_cstr):
    plant, _ = aerated_cstr
    sol = held_solution(plant, 3)
    mb = plant.mass_balance(sol, components=("COD", "N"), effluent_ports=[])
    for q in ("COD", "N"):
        assert any("no outlet" in note for note in mb[q].notes)
    closed_off = plant.mass_balance(sol, components=("N",), influent_ports=[], effluent_ports=[])
    assert not any("no outlet" in note for note in closed_off["N"].notes)
