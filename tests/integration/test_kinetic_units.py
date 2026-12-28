"""The reactor units share one reaction term and one operating temperature.

Every kinetic plant unit (CSTR, MBR, SBR, IFAS/MBBR, ADM1 digester) builds its
reaction term from ``CompiledModel.dCdt`` -- the canonical term with the
negative-state clip and the positivity limiter -- and every unit whose
temperature the plant tracks runs its kinetics at the temperature the plant
hands it. These tests pin that by single RHS evaluations (no stiff solve):

- an MBR's and an SBR's reaction term equals ``model.dCdt`` for a model with a
  positivity limiter (ASM2d), at a state where the limiter is active;
- under a heat-balance temperature model an MBR's and an IFAS tank's kinetics
  run at their own lagged temperature state, not the inlet temperature;
- ``Plant.set_temperature`` reaches an MBR and an SBR.
"""

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import (
    Aeration,
    CSTRUnit,
    IFASUnit,
    InterfaceSettling,
    MBRUnit,
    Plant,
    SBRPhase,
    SBRUnit,
)
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.streams import Stream
from tests.conftest import FIXTURES

_ASM1_PARTS = ["XI", "XS", "XB_H", "XB_A", "XP", "XND"]


def _limited_state(model):
    """A substrate-rich state with oxygen and nitrate below the positivity
    threshold, so the limiter throttles their (net) consumption."""
    C = np.asarray(model.default_concentrations(), dtype=float).copy()
    thr = model.positivity_threshold
    values = {"SF": 50.0, "SA": 50.0, "SNH4": 20.0, "SPO4": 5.0, "SALK": 0.005}
    values.update({"XH": 2000.0, "XPAO": 500.0, "XAUT": 100.0, "XPHA": 50.0, "XPP": 50.0})
    values.update({"SO2": 0.2 * thr, "SNO3": 0.2 * thr})
    for sp, v in values.items():
        C[model.species_index[sp]] = v
    return jnp.asarray(C)


def _limiter_is_active(model, C, conditions):
    """The limited and unlimited terms must differ, or the test proves nothing."""
    params = model.default_parameters()
    raw = model.compute_stoich(params).T @ model.rates(C, params, conditions, 0)
    limited = model.dCdt(C, params, conditions, 0)
    return float(jnp.max(jnp.abs(raw - limited)))


# ----- positivity limiter ----------------------------------------------------


def test_mbr_reaction_term_is_model_dCdt(asm2d):
    """With no flow and no aeration an MBR's species derivative is exactly its
    reaction term, which must be the limited ``model.dCdt``."""
    mbr = MBRUnit(
        "mbr",
        asm2d,
        volume=1000.0,
        waste_flow=0.0,
        membrane_area=500.0,
        conditions={"T": 293.15},
    )
    C = _limited_state(asm2d)
    conditions = {"T": jnp.asarray([293.15])}
    assert _limiter_is_active(asm2d, C, conditions) > 1e-3
    params = asm2d.default_parameters()
    feed = Stream(Q=jnp.asarray(0.0), C=jnp.zeros(asm2d.n_species), model=asm2d)
    state = jnp.concatenate([C, jnp.zeros(1)])
    d = mbr.rhs(jnp.asarray(0.0), state, {"feed": feed}, params)
    expected = asm2d.dCdt(C, params, conditions, 0)
    np.testing.assert_allclose(d[: asm2d.n_species], expected, rtol=1e-12, atol=0.0)


def test_sbr_reaction_term_is_model_dCdt(asm2d):
    """In an unfed, unaerated, undecanted phase an SBR's species derivative is
    exactly its reaction term, which must be the limited ``model.dCdt``."""
    sbr = SBRUnit(
        "sbr",
        asm2d,
        [SBRPhase("react", 1.0)],
        full_volume=1000.0,
        feed_flow=None,
        feed="continuous",
        decant_flow=0.0,
        settling=InterfaceSettling(v_settle=1.0, area=1.0),
        conditions={"T": 293.15},
        oxygen_species="SO2",
    )
    C = _limited_state(asm2d)
    conditions = {"T": jnp.asarray([293.15])}
    assert _limiter_is_active(asm2d, C, conditions) > 1e-3
    params = asm2d.default_parameters()
    state = jnp.concatenate([C, jnp.asarray([500.0]), sbr.settling.initial_extra_state()])
    feed = Stream(Q=jnp.asarray(0.0), C=jnp.zeros(asm2d.n_species), model=asm2d)
    d = sbr.rhs(jnp.asarray(0.5), state, {"feed": feed}, params)
    expected = asm2d.dCdt(C, params, conditions, 0)
    np.testing.assert_allclose(d[: asm2d.n_species], expected, rtol=1e-12, atol=0.0)


# ----- heat-balance operating temperature -----------------------------------

_T_UNIT = 293.15  # the unit's condition, so its heat-balance state starts here
_T_FEED = 283.15  # a colder influent


def _single_unit_plant(model, unit, port, T_feed, temperature_model=None):
    plant = Plant("one", time_unit="d")
    plant.add_unit(unit)
    infl = InfluentSeries.constant(
        model, SS=300.0, SNH=40.0, XS=200.0, XB_H=80.0, SO=1.0, Q=1000.0
    )
    infl = dataclasses.replace(infl, T=jnp.full_like(infl.Q, T_feed))
    plant.add_influent("feed", infl, to=f"{unit.name}.{port}")
    if temperature_model is not None:
        plant.set_temperature_model(temperature_model)
    plant._build_state_layout()
    return plant


def _unit_derivative(plant, name, conc_state):
    """The unit's block of the plant derivative at the given unit state (the
    heat-balance temperature, if any, left at its seed)."""
    y0 = plant.initial_state(overrides={name: conc_state})
    d = plant.derivative(y0, params=plant.default_parameters())
    start, size = plant._state_layout[name]
    return d[start : start + size]


def _mbr(model):
    return MBRUnit(
        "mbr",
        model,
        volume=1000.0,
        waste_flow=20.0,
        membrane_area=500.0,
        particulate_species=_ASM1_PARTS,
        rejection=0.999,
        aeration=Aeration(kla=240.0),
        conditions={"T": _T_UNIT},
    )


def _ifas(model):
    return IFASUnit(
        name="ifas",
        model=model,
        volume=1000.0,
        input_port_names=["in"],
        specific_surface_area=500.0,
        fill_fraction=0.4,
        biofilm_thickness=5e-4,
        n_layers=4,
        aeration=Aeration(kla=240.0),
        conditions={"T": _T_UNIT},
    )


@pytest.mark.parametrize("make, port", [(_mbr, "feed"), (_ifas, "in")], ids=["mbr", "ifas"])
def test_heat_balance_kinetics_run_at_the_unit_temperature_state(bsm2_asm1, make, port):
    """Under the heat-balance model the unit's temperature state starts at its
    293.15 K condition while the influent is at 283.15 K. Its kinetics must run
    at the state, so its derivative equals that of the same unit in an
    algebraic-temperature plant whose influent is at 293.15 K (where the inlet
    temperature is the operating temperature) -- and differs from the one fed at
    283.15 K, which is what reading the inlet temperature would give."""
    unit_hb = make(bsm2_asm1)
    hb = _single_unit_plant(bsm2_asm1, unit_hb, port, _T_FEED, aquakin.HeatBalanceTemperature())
    assert hb._temperature_units == [unit_hb.name]
    state = unit_hb.initial_state()
    state = state.at[bsm2_asm1.species_index["XB_A"]].set(150.0)
    state = state.at[bsm2_asm1.species_index["SNH"]].set(20.0)

    at_state = _unit_derivative(
        _single_unit_plant(bsm2_asm1, make(bsm2_asm1), port, _T_UNIT), unit_hb.name, state
    )
    at_inlet = _unit_derivative(
        _single_unit_plant(bsm2_asm1, make(bsm2_asm1), port, _T_FEED), unit_hb.name, state
    )
    # The temperature must matter for this check to discriminate.
    assert float(jnp.max(jnp.abs(at_state - at_inlet))) > 1e-3

    got = _unit_derivative(hb, unit_hb.name, state)
    np.testing.assert_allclose(got, at_state, rtol=1e-12, atol=1e-12)


# ----- Plant.set_temperature ------------------------------------------------


def test_plant_set_temperature_reaches_mbr_and_sbr(bsm2_asm1):
    """``Plant.set_temperature`` sets the T condition of an MBR and an SBR, and
    their kinetics then match a unit built at that temperature."""
    mbr = _mbr(bsm2_asm1)
    sbr = SBRUnit(
        "sbr",
        bsm2_asm1,
        [SBRPhase("react", 1.0, kla=240.0)],
        full_volume=1000.0,
        feed_flow=None,
        feed="continuous",
        decant_flow=0.0,
        settling=InterfaceSettling(v_settle=1.0, area=1.0),
        particulate_species=_ASM1_PARTS,
        conditions={"T": _T_UNIT},
    )
    plant = Plant("two", time_unit="d")
    plant.add_unit(mbr)
    plant.add_unit(sbr)
    plant.add_influent(
        "feed", InfluentSeries.constant(bsm2_asm1, SS=300.0, Q=1000.0), to="mbr.feed"
    )
    plant.connect("mbr.permeate", "sbr.feed")
    plant.set_temperature(10.0)
    assert mbr.conditions["T"] == pytest.approx(283.15)
    assert sbr.conditions["T"] == pytest.approx(283.15)

    params = bsm2_asm1.default_parameters()
    C = bsm2_asm1.default_concentrations().at[bsm2_asm1.species_index["XB_A"]].set(150.0)
    feed = Stream(Q=jnp.asarray(0.0), C=jnp.zeros(bsm2_asm1.n_species), model=bsm2_asm1)
    t = jnp.asarray(0.5)

    sbr_ref = dataclasses.replace(sbr, conditions={"T": 283.15})
    s_state = jnp.concatenate([C, jnp.asarray([500.0]), sbr.settling.initial_extra_state()])
    np.testing.assert_allclose(
        sbr.rhs(t, s_state, {"feed": feed}, params),
        sbr_ref.rhs(t, s_state, {"feed": feed}, params),
        rtol=1e-12,
        atol=0.0,
    )
    mbr_ref = dataclasses.replace(mbr, conditions={"T": 283.15})
    m_state = jnp.concatenate([C, jnp.zeros(1)])
    np.testing.assert_allclose(
        mbr.rhs(t, m_state, {"feed": feed}, params),
        mbr_ref.rhs(t, m_state, {"feed": feed}, params),
        rtol=1e-12,
        atol=0.0,
    )


# ----- mass balance ---------------------------------------------------------


def test_mass_balance_reaction_term_is_the_units_reaction_term(asm2d):
    """``plant.mass_balance`` integrates each reactor's reaction term; it must be
    the limited ``model.dCdt`` the reactor's ``rhs`` integrates, not the raw
    ``stoich.T @ rates``."""
    from aquakin.plant import CSTRUnit
    from aquakin.plant.balance import _reaction_terms_at

    tank = CSTRUnit("tank", asm2d, volume=1000.0, input_port_names=["in"],
                    conditions={"T": 293.15})
    plant = Plant("one", time_unit="d")
    plant.add_unit(tank)
    plant.add_influent("feed", InfluentSeries.constant(asm2d, SF=50.0, Q=1000.0), to="tank.in")
    plant._build_state_layout()
    plant._build_parameter_layout()
    C = _limited_state(asm2d)
    conditions = {"T": jnp.asarray([293.15])}
    assert _limiter_is_active(asm2d, C, conditions) > 1e-3
    params = plant.default_parameters()
    got = _reaction_terms_at(plant, 0.0, C, params, ["tank"])["tank"]
    expected = asm2d.dCdt(C, asm2d.default_parameters(), conditions, 0)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=0.0)


# ----- models without a T condition, and the IFAS set_temperature -----------

@pytest.fixture
def no_t_model(tmp_path):
    """The co-stripping toy model with its (unused) ``T`` condition removed and
    no ``V_liq`` parameter: a model the temperature can never reach."""
    text = (FIXTURES / "stripped_gas_model.yaml").read_text()
    start = text.index("conditions:")
    end = text.index("reactions:")
    path = tmp_path / "no_t_model.yaml"
    path.write_text(text[:start] + text[end:])
    model = aquakin.load_model_from_file(path)
    assert list(model.conditions_required) == []
    assert "V_liq" not in model.param_index
    return model


def test_model_without_t_runs_kinetics_static_and_aeration_at_the_inlet_T(no_t_model):
    """A model with no ``T`` condition keeps its static rate conditions whatever
    the inlet temperature, while the aeration correction still follows the inlet
    temperature; ``set_temperature`` is a no-op for it."""
    from aquakin.plant import CSTRUnit
    from aquakin.plant.cstr import aeration_transfer

    m = no_t_model
    tank = CSTRUnit("tank", m, volume=1000.0, input_port_names=["in"],
                    aeration=Aeration(kla=100.0, temperature_correction=True))
    params = m.default_parameters()
    C = m.default_concentrations()
    C_in = m.concentrations({"SS": 200.0})
    Q, V = 500.0, 1000.0

    def rhs_at(T):
        s = Stream(Q=jnp.asarray(Q), C=C_in, model=m, scalars={"T": jnp.asarray(T)})
        return tank.rhs(jnp.asarray(0.0), C, {"in": s}, params)

    for T in (283.15, 303.15):
        expected = ((Q / V) * (C_in - C) + m.dCdt(C, params, {}, 0)
                    + aeration_transfer(tank._av, C, jnp.asarray(T), None, m))
        np.testing.assert_allclose(rhs_at(T), expected, rtol=1e-12, atol=1e-12)
    # The aeration correction must actually respond for the check to discriminate.
    assert float(jnp.max(jnp.abs(rhs_at(283.15) - rhs_at(303.15)))) > 1e-3

    before = rhs_at(293.15)
    tank.set_temperature(300.0)
    assert tank.conditions == {}
    np.testing.assert_array_equal(rhs_at(293.15), before)


def test_digester_without_v_liq_leaves_the_parameters_alone(no_t_model):
    """A digester model with no ``V_liq`` parameter: its reaction term is the
    plain ``model.dCdt`` at the given parameters, plus the dilution."""
    from aquakin.plant import ADM1DigesterUnit

    m = no_t_model
    dig = ADM1DigesterUnit(name="dig", model=m, volume=800.0)
    params = m.default_parameters()
    C = m.default_concentrations()
    C_in = m.concentrations({"SS": 120.0, "SN2O": 3.0})
    s = Stream(Q=jnp.asarray(100.0), C=C_in, model=m)
    got = dig.rhs(jnp.asarray(0.0), C, {"inlet": s}, params)
    expected = m.dCdt(C, params, {}, 0) + (100.0 / 800.0) * (C_in - C)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)


def test_plant_set_temperature_reaches_ifas_bulk_and_biofilm(bsm2_asm1):
    """``Plant.set_temperature`` sets an IFAS tank's ``T`` for the bulk and the
    biofilm: its derivative then equals that of a tank built at that
    temperature, and differs from the one at its old temperature."""
    ifas = _ifas(bsm2_asm1)
    plant = Plant("one", time_unit="d")
    plant.add_unit(ifas)
    plant.add_influent("feed", InfluentSeries.constant(bsm2_asm1, SS=300.0, Q=1000.0), to="ifas.in")
    params = bsm2_asm1.default_parameters()
    state = ifas.initial_state().at[bsm2_asm1.species_index["XB_A"]].set(150.0)
    feed = Stream(Q=jnp.asarray(1000.0), C=bsm2_asm1.concentrations({"SS": 300.0}), model=bsm2_asm1)
    t = jnp.asarray(0.0)
    before = ifas.rhs(t, state, {"in": feed}, params)

    plant.set_temperature(10.0)
    assert ifas.conditions["T"] == pytest.approx(283.15)
    assert float(ifas._biofilm.conditions.fields["T"][0]) == pytest.approx(283.15)

    ref_built = dataclasses.replace(_ifas(bsm2_asm1), conditions={"T": 283.15})
    after = ifas.rhs(t, state, {"in": feed}, params)
    np.testing.assert_allclose(after, ref_built.rhs(t, state, {"in": feed}, params),
                               rtol=1e-12, atol=1e-12)
    assert float(jnp.max(jnp.abs(after - before))) > 1e-3


def test_a_heated_digester_effluent_leaves_at_its_operating_temperature(adm1):
    """The effluent is at the digester's ``T`` (308.15 K), not at its feed's
    (288.15 K), and carries the feed temperature beside it; a feed with no
    temperature leaves the effluent without one."""
    from aquakin.plant import ADM1DigesterUnit
    from aquakin.plant.streams import FEED_T_SCALAR

    dig = ADM1DigesterUnit(name="dig", model=adm1, volume=3400.0)
    params = adm1.default_parameters()
    feed = Stream(Q=jnp.asarray(100.0), C=adm1.default_concentrations(), model=adm1,
                  scalars={"T": jnp.asarray(288.15)})
    (effluent,) = dig.compute_outputs(0.0, dig.initial_state(), {"inlet": feed}, params).values()
    assert float(effluent.scalars["T"]) == 308.15
    assert float(effluent.scalars[FEED_T_SCALAR]) == pytest.approx(288.15, rel=1e-12)
    agnostic = dataclasses.replace(feed, scalars={})
    (effluent,) = dig.compute_outputs(0.0, dig.initial_state(), {"inlet": agnostic}, params).values()
    assert effluent.scalars == {}


def test_the_adm_to_asm_interface_returns_the_effluent_to_its_feed_temperature(adm1, bsm2_asm1):
    """BSM2's interface assumes heat exchangers: the water line downstream of a
    digester at 308.15 K takes the digester's feed temperature (288.15 K), as
    the benchmark's ADM-to-ASM interface outputs the temperature that entered
    its ASM-to-ADM interface. A tank fed through it runs at 288.15 K."""
    from aquakin.plant import ADM1DigesterUnit
    from aquakin.plant.interfaces import ADM1toASM1

    plant = Plant("dig", time_unit="d")
    plant.add_unit(ADM1DigesterUnit(name="dig", model=adm1, volume=3400.0))
    plant.add_unit(CSTRUnit(name="tank", model=bsm2_asm1, volume=100.0,
                            input_port_names=["inlet"], conditions={"T": 293.15}))
    plant.add_influent("feed", InfluentSeries.constant(adm1, Q=170.0, T=288.15), to="dig")
    plant.connect("dig", "tank", translator=ADM1toASM1(source_model=adm1, target_model=bsm2_asm1))
    plant._build_state_layout()
    outs = plant.outputs_at(0.0, plant.initial_state())
    assert float(outs[("dig", "effluent")].scalars["T"]) == 308.15
    assert float(outs[("tank", "out")].scalars["T"]) == pytest.approx(288.15, rel=1e-12)
    assert "T_feed" not in outs[("tank", "out")].scalars


def test_the_adm_to_asm_interface_keeps_a_temperature_with_no_feed_temperature(adm1, bsm2_asm1):
    """A stream that carries no feed temperature keeps its own, or stays
    temperature-agnostic: the interface restores only what was recorded."""
    from aquakin.plant.interfaces import ADM1toASM1
    from aquakin.plant.translators import translated_scalars

    adm2asm = ADM1toASM1(source_model=adm1, target_model=bsm2_asm1)
    assert translated_scalars(adm2asm, {}) == {}
    kept = translated_scalars(adm2asm, {"T": jnp.asarray(300.0)})
    assert list(kept) == ["T"] and float(kept["T"]) == 300.0
    restored = translated_scalars(adm2asm, {"T": jnp.asarray(308.15), "T_feed": jnp.asarray(288.15)})
    assert list(restored) == ["T"] and float(restored["T"]) == 288.15


def _reactor(kind, model):
    """A 1000 m3 unit of ``kind`` built to run ``model`` at 35 deg C."""
    warm = {"T": 308.15}
    if kind is SBRUnit:
        phases = [SBRPhase("fill", 0.5, feed=True), SBRPhase("decant", 0.5, decant=True)]
        return SBRUnit("u", model, phases, 1000.0, None, 100.0, InterfaceSettling(400.0, 200.0),
                       feed="continuous", conditions=warm)
    if kind is IFASUnit:
        return IFASUnit("u", model, volume=1000.0, input_port_names=["in"], specific_surface_area=500.0,
                        fill_fraction=0.3, biofilm_thickness=2e-4, conditions=warm)
    if kind is MBRUnit:
        return MBRUnit("u", model, 1000.0, conditions=warm)
    return CSTRUnit("u", model, 1000.0, ["in"], conditions=warm)


@pytest.mark.parametrize("kind", [CSTRUnit, IFASUnit, MBRUnit, SBRUnit])
def test_a_tank_refuses_a_model_that_carries_its_headspace(adm1, asm1, kind):
    """ADM1 scales the gas it transfers by its own 3400 m3 of liquid, which only
    the digester unit replaces by its volume: a 1000 m3 CSTR reported 1086 kg CH4/d
    where the digester gives 321. Refused when built and when the model is swapped."""
    refusal = "cannot run model 'adm1', which carries a headspace .*S_gas_ch4.*ADM1DigesterUnit"
    with pytest.raises(ValueError, match=refusal):
        _reactor(kind, adm1)
    unit = _reactor(kind, asm1)
    unit.model = adm1
    with pytest.raises(ValueError, match=refusal):
        unit.static_temperature_K()


def test_only_the_adm1_digester_keeps_a_models_headspace(adm1):
    """Every other shipped unit that runs a model's reactions is one that refuses it."""
    from aquakin.plant import ADM1DigesterUnit
    from aquakin.plant.kinetic import KineticUnit

    def below(cls):
        return {cls}.union(*(below(sub) for sub in cls.__subclasses__()))

    shipped = {cls for cls in below(KineticUnit) if cls.__module__.startswith("aquakin.")}
    assert {CSTRUnit, IFASUnit, MBRUnit, SBRUnit} < shipped
    assert {cls for cls in shipped if cls.keeps_model_headspace} == {ADM1DigesterUnit}
    assert ADM1DigesterUnit("dig", adm1, 1000.0).model is adm1


def test_a_digesters_methane_is_what_its_reactions_make(adm1):
    """The gas a digester of any size gains is the gas its liquid loses: at a state
    where nothing flows, no methane is made but by the reactions. The two sizes
    give the same methane per volume of liquid, liquid and headspace together."""
    from aquakin.plant import ADM1DigesterUnit

    made = []
    params = adm1.default_parameters().at[adm1.param_index["k_P"]].set(0.0)  # nothing vented
    for volume in (1000.0, 3400.0):
        dig = ADM1DigesterUnit("dig", adm1, volume)
        state = dig.initial_state()
        feed = Stream(Q=jnp.asarray(0.0), C=adm1.default_concentrations(), model=adm1, scalars={})
        rate = dig.rhs(0.0, state, {"inlet": feed}, params)
        volumes = dig.compartment_volumes(state, params)
        gained = (float(rate[adm1.species_index["S_ch4"]]) * float(volumes["liquid"])
                  + float(rate[adm1.species_index["S_gas_ch4"]]) * float(volumes["gas"]))
        made.append(gained / volume)
    assert made[0] > 0.0
    assert made[0] == pytest.approx(made[1], rel=1e-10)
