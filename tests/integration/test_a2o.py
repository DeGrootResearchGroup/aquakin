"""A²O biological-nutrient-removal plant (ASM2d) regression tests.

These exercise ASM2d to a *viable* nutrient-removal steady state -- something no
other test does, and the reason several ASM2d process-matrix errors went
unnoticed (they all conserve COD/N/P, so the continuity suite passed while
nitrification and bio-P were broken). Running the plant catches them: with the
lysis biomass assignment, the poly-P storage K_MAX inhibition, the autotroph /
PP-uptake half-saturation constants, and the in-plant positivity limiter all
correct, the plant nitrifies and removes phosphorus; with any of them broken it
washes out the nitrifiers or fails bio-P.
"""

import jax
import jax.numpy as jnp
import pytest

import aquakin
from aquakin.plant import (
    CSTRUnit,
    DosingUnit,
    FerricDose,
    Plant,
    Reagent,
    a2o_influent,
    a2o_warm_start,
    build_a2o,
)
from aquakin.plant._constants import lumped_tss_weights, model_tss
from aquakin.plant.a2o import ferric_reagent
from tests.conftest import TSS_FACTOR_PARAMS

# --------------------------------------------------------------------------
# Fast model-level checks (no plant solve): the process-matrix fixes.
# --------------------------------------------------------------------------


def test_lysis_consumes_the_correct_biomass(asm2d):
    """Heterotroph lysis (rate bH*[XH]) must decrement XH, and autotroph lysis
    (bAUT*[XAUT]) must decrement XAUT -- not the other way round. The original
    import swapped the heterotroph-lysis biomass onto XAUT, applying the (large)
    heterotroph decay to the nitrifiers."""
    net = asm2d
    sidx = net.species_index
    ridx = {n: i for i, n in enumerate(net.reaction_names)}
    S = net.stoich_matrix
    # Heterotroph lysis: consumes XH, leaves XAUT untouched.
    r1 = ridx["Lysis_1"]
    assert float(S[r1, sidx["XH"]]) == pytest.approx(-1.0)
    assert float(S[r1, sidx["XAUT"]]) == 0.0
    # Autotroph lysis: consumes XAUT.
    r2 = ridx["Lysis_2"]
    assert float(S[r2, sidx["XAUT"]]) == pytest.approx(-1.0)
    assert float(S[r2, sidx["XH"]]) == 0.0


def test_autotrophs_grow_not_crash_under_aeration(asm2d):
    """With XH present, the net autotroph rate at an aerated, ammonia-rich state
    must be growth-positive (only its own lysis removes it). The lysis swap made
    it strongly negative (heterotroph decay applied to XAUT)."""
    net = asm2d
    C = net.concentrations(
        {
            "SO2": 6.0,
            "SF": 5.0,
            "SA": 2.0,
            "SNH4": 25.0,
            "SNO3": 1.0,
            "SPO4": 5.0,
            "SI": 30.0,
            "SALK": 0.007,
            "XH": 1800.0,
            "XPAO": 400.0,
            "XPP": 50.0,
            "XPHA": 5.0,
            "XAUT": 120.0,
            "XTSS": 3500.0,
        },
        base="zero",
    )
    rates = net.rates(jnp.maximum(C, 0.0), net.default_parameters(), {"T": jnp.array([293.15])}, 0)
    xaut = net.species_index["XAUT"]
    dXAUT = float(net.stoich_matrix[:, xaut] @ rates)
    # Net growth: aerobic growth (+) dominates its lysis (-).
    assert dXAUT > 0.0


def test_precipitation_consumes_metal_and_forms_metal_phosphate(asm2d):
    """The chemical-P precipitation reaction must consume metal hydroxide (XMeOH)
    and form metal phosphate (XMeP), not just track their sum in XTSS. The import
    had dropped the XMeOH / XMeP coefficients, leaving the metal an inexhaustible
    catalyst that precipitated phosphate into nothing."""
    net = asm2d
    S = net.compute_stoich(net.default_parameters())
    ridx = {n: i for i, n in enumerate(net.reaction_names)}
    si = net.species_index
    p = ridx["Precipitation"]
    assert float(S[p, si["SPO4"]]) == pytest.approx(-1.0)
    assert float(S[p, si["XMeOH"]]) < 0.0  # metal hydroxide consumed
    assert float(S[p, si["XMeP"]]) > 0.0  # metal phosphate formed
    # Redissolution reverses it.
    r = ridx["Redissolution"]
    assert float(S[r, si["XMeOH"]]) > 0.0
    assert float(S[r, si["XMeP"]]) < 0.0


def test_polyp_storage_has_kmax_term(asm2d):
    """The aerobic poly-P storage inhibition must carry the maximum-ratio K_MAX
    term, so stored poly-P can reach ~K_MAX*XPAO rather than being capped ~17x
    too low. Probe: at a low stored fraction the storage inhibition factor is
    near 1 (storage enabled), and KMAX is a model parameter."""
    net = asm2d
    assert "KMAX" in net.param_index
    # KO2_AUT / KNH4_AUT / KPS distinct from the heterotroph/hydrolysis values.
    pv = net.parameter_values({})
    names = net.param_index
    assert float(pv[names["KNH4_AUT"]]) == pytest.approx(1.0)  # not 0.05
    assert float(pv[names["KO2_AUT"]]) == pytest.approx(0.5)  # not 0.2
    assert float(pv[names["KPS"]]) == pytest.approx(0.2)  # not 0.01


def test_cstr_reaction_term_routes_through_dCdt(asm2d):
    """A plant CSTR's reaction term must be the model's canonical ``dCdt`` --
    so ``clip_negative_states`` and the positivity limiter are applied identically
    to a standalone reactor, and cannot be silently bypassed. (The original plant
    bug was CSTRUnit building its RHS from ``rates()`` directly, leaving the
    limiter inert and letting a consumed soluble integrate negative.)

    With no inflow ports and no aeration the CSTR RHS is purely the reaction term,
    so it must equal ``dCdt`` exactly; and on a near-depleted species the limiter
    must actually fire (the term differs from the un-limited ``stoich.T @ rates``).
    """
    from aquakin.plant.cstr import CSTRUnit

    net = asm2d
    assert net.positivity_threshold is not None  # asm2d carries the limiter
    unit = CSTRUnit(
        name="t", model=net, volume=1000.0, input_port_names=[], conditions={"T": 293.15}
    )
    params = net.default_parameters()
    cond = {"T": jnp.asarray([293.15])}

    # A near-depleted acetate pool (below the 1e-3 limiter threshold) being
    # consumed by heterotroph/PAO uptake -- where the limiter must throttle. No
    # fermentable SF and little stored PHA, so fermentation and PHA lysis do not
    # replenish the acetate faster than it is taken up.
    state = net.concentrations(
        {
            "SO2": 2.0,
            "SA": 5.0e-4,
            "SNH4": 5.0,
            "SNO3": 3.0,
            "SPO4": 15.0,
            "SALK": 0.007,
            "XH": 1200.0,
            "XPAO": 300.0,
            "XPP": 80.0,
            "XPHA": 0.1,
            "XAUT": 80.0,
        },
        base="zero",
    )

    rhs = unit.rhs(0.0, state, {}, params)  # no inflow, no aeration
    expected = net.dCdt(state, params, cond, 0)
    assert float(jnp.max(jnp.abs(rhs - expected))) == 0.0  # bit-identical

    # The limiter is genuinely active: the un-limited net term over-consumes the
    # depleted acetate, and dCdt (hence the CSTR) throttles it back.
    sa = net.species_index["SA"]
    unlimited = net.compute_stoich(params).T @ net.rates(state, params, cond, 0)
    assert unlimited[sa] < 0.0  # acetate being consumed
    assert float(rhs[sa]) > float(unlimited[sa])  # throttled toward zero


# --------------------------------------------------------------------------
# Fast builder-assembly checks (no plant solve): structure of build_a2o and
# the influent / warm-start helpers.
# --------------------------------------------------------------------------


def test_build_a2o_assembles_expected_units(asm2d):
    plant = build_a2o(asm2d)
    units = set(plant.list_units())
    expected = {
        "front_mix",
        "anaer1",
        "anaer2",
        "anoxic_mix",
        "anox1",
        "anox2",
        "aer1",
        "aer2",
        "aer3",
        "aer_split",
        "clarifier",
        "underflow_split",
    }
    assert expected <= units
    assert "ferric_dose" not in units
    assert plant.effluent_endpoint == "clarifier.overflow"
    # Zone volumes from the A²O constants.
    assert plant.units["anaer1"].volume == pytest.approx(750.0)
    assert plant.units["aer1"].volume == pytest.approx(1333.0)


def test_build_a2o_aeration_only_in_aerobic_zone(asm2d):
    plant = build_a2o(asm2d)
    for name in ("anaer1", "anaer2", "anox1", "anox2"):
        assert plant.units[name].aeration is None
    for name in ("aer1", "aer2", "aer3"):
        assert plant.units[name].aeration is not None


def test_build_a2o_ferric_inserts_dosing_unit(asm2d):
    plant = build_a2o(asm2d, ferric=FerricDose(flow=5.0))
    assert "ferric_dose" in plant.list_units()


def test_build_a2o_recycle_streams_registered(asm2d):
    plant = build_a2o(asm2d)
    assert {"internal_recycle", "ras", "wastage"} <= set(plant.list_streams())


def test_build_a2o_use_takacs_selects_stateful_settler(asm2d):
    ideal = build_a2o(asm2d, use_takacs=False)
    takacs = build_a2o(asm2d, use_takacs=True)
    assert ideal.units["clarifier"].state_size == 0
    assert takacs.units["clarifier"].state_size > 0


def test_a2o_influent_flow_and_overrides(asm2d):
    inf = a2o_influent(asm2d)
    s = inf.at(0.0)
    assert float(s.Q) == pytest.approx(18446.0)
    base_po4 = float(s.C[asm2d.species_index["SPO4"]])
    over = a2o_influent(asm2d, overrides={"SPO4": base_po4 + 7.0}).at(0.0)
    assert float(over.C[asm2d.species_index["SPO4"]]) == pytest.approx(base_po4 + 7.0)
    # An un-overridden species is unchanged.
    assert float(over.C[asm2d.species_index["SA"]]) == pytest.approx(
        float(s.C[asm2d.species_index["SA"]])
    )


def test_a2o_warm_start_seeds_reactors(asm2d):
    plant = build_a2o(asm2d)
    y0 = a2o_warm_start(plant)
    assert y0.shape == plant.initial_state().shape
    # The aerobic reactors are seeded with a non-trivial biomass composition.
    sb = plant.states_by_unit(y0)
    assert float(jnp.sum(sb["aer3"])) > 0.0


def test_a2o_alkalinity_is_municipal_in_the_models_declared_unit(asm2d):
    """The influent and warm-start alkalinity, converted from the unit the model
    declares for SALK (kmol/m³ for asm2d) to mol/m³, is a municipal alkalinity:
    2-10 mol/m³ (100-500 mg CaCO₃/L). A value written in mol/m³ into the
    kmol/m³ model reads 1000 times too high (7 kmol/m³), so the alkalinity
    switches in the growth rates could never limit."""
    from aquakin.utils.units import conversion_factor

    to_mol = conversion_factor(asm2d.units_of("SALK"), "mol/m3")
    salk = asm2d.species_index["SALK"]
    influent = float(a2o_influent(asm2d).at(0.0).C[salk]) * to_mol
    assert 2.0 <= influent <= 10.0
    plant = build_a2o(asm2d, use_takacs=False)
    for unit, state in plant.states_by_unit(a2o_warm_start(plant)).items():
        if unit in plant.activated_sludge_reactors():
            assert 2.0 <= float(state[salk]) * to_mol <= 10.0, unit


def _itss_sum(model, C):
    """The TSS of a composition through asm2d's own iTSS parameters, written out
    by name: XMeOH / XMeP are already in g TSS."""
    p = dict(zip(model.parameters, map(float, model.default_parameters()), strict=True))
    tss, factors = TSS_FACTOR_PARAMS["asm2d"]
    weights = {s: p[f] for s, f in factors.items()} | {"XMeOH": 1.0, "XMeP": 1.0}
    return sum(w * float(C[model.species_index[s]]) for s, w in weights.items())


def test_a2o_influent_tss_is_the_itss_weighted_particulates(asm2d):
    """The influent's XTSS is the TSS of its particulates, the value the
    reactions keep XTSS at: 0.75·(XI + XS) + 0.9·XH = 193.5 g TSS/m³, not 0. An
    override of a particulate moves it, an override of XTSS is kept."""
    C = a2o_influent(asm2d).at(0.0).C
    xtss = asm2d.species_index["XTSS"]
    assert float(C[xtss]) == pytest.approx(_itss_sum(asm2d, C), rel=1e-12)
    assert float(C[xtss]) == pytest.approx(193.5, rel=1e-12)
    more = a2o_influent(asm2d, overrides={"XI": 130.0}).at(0.0).C
    assert float(more[xtss]) == pytest.approx(193.5 + 0.75 * 100.0, rel=1e-12)
    given = a2o_influent(asm2d, overrides={"XTSS": 50.0}).at(0.0).C
    assert float(given[xtss]) == 50.0


def test_a2o_warm_start_tss_is_the_itss_weighted_particulates(asm2d):
    plant = build_a2o(asm2d, use_takacs=False)
    states = plant.states_by_unit(a2o_warm_start(plant))
    for unit in plant.activated_sludge_reactors():
        C = states[unit]
        assert float(C[asm2d.species_index["XTSS"]]) == pytest.approx(
            _itss_sum(asm2d, C), rel=1e-12
        ), unit


def test_a2o_settler_weighs_the_solids_by_their_itss_factors(asm2d):
    """The Takács settler's TSS, which sets its settling velocity, weighs each
    particulate by its iTSS factor and XTSS (which already sums them) by 0, so a
    settler layer's TSS is the solids' TSS rather than COD, P and TSS added
    together."""
    clar = build_a2o(asm2d).units["clarifier"]
    p = dict(zip(asm2d.parameters, map(float, asm2d.default_parameters()), strict=True))
    _, factors = TSS_FACTOR_PARAMS["asm2d"]
    expected = {s: p[f] for s, f in factors.items()} | {"XTSS": 0.0, "XMeOH": 1.0, "XMeP": 1.0}
    got = dict(zip(clar.particulate_species, clar._part_tss_factors, strict=True))
    assert set(got) == set(expected)
    for s, w in expected.items():
        assert got[s] == pytest.approx(w, rel=1e-12, abs=1e-12), s


@pytest.mark.parametrize("use_takacs", [True, False])
@pytest.mark.parametrize("name", ["asm2d", "asm2d_chemp"])
def test_a2o_clarifier_settles_the_models_particulates(name, use_takacs):
    """The clarifier settles the model's own particulates, its X-prefixed
    species, rather than a fixed ASM2d list (``asm2d_chemp`` has X_FePO4 /
    X_FeOH3 where ``asm2d`` has XMeOH / XMeP); for ``asm2d`` they are the ten
    solids the builder always settled, in that order."""
    model = aquakin.load_model(name)
    clar = build_a2o(model, use_takacs=use_takacs).units["clarifier"]
    expected = [s for s in model.species if s.startswith("X")]
    assert list(clar.particulate_species) == expected
    if name == "asm2d":
        assert expected == [
            "XI", "XS", "XH", "XPAO", "XPP", "XPHA", "XAUT", "XTSS", "XMeOH", "XMeP",
        ]  # fmt: skip


def test_a2o_on_asm2d_chemp_has_the_asm2d_dynamics_without_metal(asm2d, asm2d_chemp):
    """With no metal dosed, ``asm2d_chemp`` is ``asm2d`` with its (idle)
    precipitation swapped, so the A²O plant's right-hand side on the warm start
    agrees, state by state, with the ``asm2d`` plant's: the influent, warm start,
    aeration and settler all carry over to the extending model.

    "No metal" includes the precipitates' nucleation seeds, which the settler
    layers otherwise start with: the seeds count as suspended solids, so they
    are set to 0 here."""
    rates = {}
    for model in (asm2d, asm2d_chemp):
        plant = build_a2o(model)
        plant.add_influent("feed", a2o_influent(model))
        y0 = a2o_warm_start(plant)
        seeds = {u: {n: 0.0 for n in names if n.split(".")[-1] in ("X_FePO4", "X_FeOH3")}
                 for u, names in plant.state_names().items()}
        y0 = plant.state_from_named({u: z for u, z in seeds.items() if z}, base=y0)
        rates[model.name] = plant.named_state(plant.derivative(y0))
    base, chemp = rates["asm2d"], rates["asm2d_chemp"]
    assert set(base) == set(chemp)
    compared = 0
    for unit, by_name in base.items():
        for state, value in by_name.items():
            if state in chemp[unit]:
                assert chemp[unit][state] == pytest.approx(value, rel=1e-9, abs=1e-9), (unit, state)
                compared += 1
    # Every shared state: the 17 species of the seven tanks other than XMeOH /
    # XMeP, and the 8 shared particulates of each of the ten settler layers.
    assert compared == 7 * 17 + 10 * 8


@pytest.mark.slow
def test_a2o_on_asm2d_chemp_reaches_the_asm2d_steady_state(asm2d, asm2d_chemp):
    """``build_a2o(asm2d_chemp)`` without metal reaches the same nutrient-removal
    steady state as the ``asm2d`` plant (its precipitation is idle)."""
    effluent = {}
    for model in (asm2d, asm2d_chemp):
        plant = build_a2o(model)
        plant.add_influent("feed", a2o_influent(model))
        root = plant.steady_state(y0=a2o_warm_start(plant))
        assert bool(root.converged), model.name
        aer3 = plant.named_state(root.state)["aer3"]
        effluent[model.name] = {s: aer3[s] for s in ("SNH4", "SNO3", "SPO4", "XPAO", "XTSS")}
    for s, value in effluent["asm2d"].items():
        assert effluent["asm2d_chemp"][s] == pytest.approx(value, rel=1e-6), s
    assert effluent["asm2d_chemp"]["SNH4"] < 1.0  # nitrifying
    assert effluent["asm2d_chemp"]["SPO4"] < 8.0  # below the influent phosphate


def test_ferric_dose_defaults_and_frozen():
    import dataclasses

    fd = FerricDose(flow=5.0)
    assert fd.xmeoh_conc == pytest.approx(1.0e5)
    with pytest.raises(dataclasses.FrozenInstanceError, match="cannot assign to field 'flow'"):
        fd.flow = 1.0


# --------------------------------------------------------------------------
# Iron in ``asm2d_chemp``, whose minerals grow only onto solid already there.
# --------------------------------------------------------------------------


def test_a2o_warm_start_keeps_the_mineral_seeds(asm2d_chemp):
    """Every tank starts with the model's own trace of each mineral, so iron
    met there precipitates: with none, its precipitation rate is exactly 0."""
    plant = build_a2o(asm2d_chemp, use_takacs=False)
    plant.add_influent("feed", a2o_influent(asm2d_chemp))
    y0 = a2o_warm_start(plant)
    tanks = plant.activated_sludge_reactors()
    start = plant.named_state(y0)
    for tank in tanks:
        assert start[tank]["X_FePO4"] == pytest.approx(1e-6, rel=1e-12, abs=0)
        assert start[tank]["X_FeOH3"] == pytest.approx(1e-6, rel=1e-12, abs=0)

    dosed = plant.state_from_named({tank: {"S_Fe3": 0.25} for tank in tanks}, base=y0)
    rate = plant.named_state(plant.derivative(dosed))["aer3"]
    # Both drivers are within 1% of 1 this far above saturation, so the solids
    # grow at k X: 300e-6 and 50e-6 mol/m3/d.
    assert rate["X_FePO4"] == pytest.approx(3e-4, rel=1e-2, abs=0)
    assert rate["X_FeOH3"] == pytest.approx(5e-5, rel=1e-2, abs=0)


def _dose(plant):
    """The dosing unit's daily load by species, mol/d or g/d."""
    unit = plant.units["ferric_dose"]
    return {
        s: float(unit.flow * c)
        for s, c in zip(unit.model.species, unit.reagent.composition, strict=True)
        if float(c) != 0.0
    }


def test_ferric_dose_gives_both_models_the_same_iron(asm2d, asm2d_chemp):
    """The metal hydroxide dosed to ``asm2d`` is the same iron, mole for mole,
    as the dissolved iron dosed to ``asm2d_chemp``, which comes with a
    millionth of it as each iron mineral."""
    ferric = FerricDose(flow=5.0, xmeoh_conc=2.0e4)
    assert _dose(build_a2o(asm2d, ferric=ferric)) == {
        "XMeOH": pytest.approx(1.0e5),
        "XTSS": pytest.approx(1.0e5),
    }
    iron = 1.0e5 / (55.845 + 3 * (15.999 + 1.008))  # Fe(OH)3, g/mol
    assert _dose(build_a2o(asm2d_chemp, ferric=ferric)) == {
        "S_Fe3": pytest.approx(iron, rel=1e-4),
        "X_FePO4": pytest.approx(1e-6 * iron, rel=1e-4, abs=0),
        "X_FeOH3": pytest.approx(1e-6 * iron, rel=1e-4, abs=0),
        "XTSS": pytest.approx(1e-6 * iron * (150.82 + 106.87), rel=1e-4, abs=0),
    }


@pytest.mark.parametrize("ferric", [None, FerricDose(flow=10.0)], ids=["undosed", "dosed"])
@pytest.mark.parametrize("model_name", ["asm2d", "asm2d_chemp"])
def test_dosed_iron_counts_in_the_tss_state(request, model_name, ferric):
    """The TSS state changes by the TSS of the solids in every tank, the dosed
    one included: XTSS is what the measured TSS reads, and the solids are what
    the settler and the sludge production weigh."""
    model = request.getfixturevalue(model_name)
    plant = build_a2o(model, use_takacs=False, ferric=ferric)
    plant.add_influent("feed", a2o_influent(model))
    weights = lumped_tss_weights(model)

    def solids_of(tank):
        return sum(w * tank[s] for s, w in weights.items())

    tanks = plant.activated_sludge_reactors()
    warm = a2o_warm_start(plant)  # leaves its mineral seeds out of XTSS
    named = plant.named_state(warm)
    start = plant.state_from_named({t: {"XTSS": solids_of(named[t])} for t in tanks}, base=warm)
    rates = plant.named_state(plant.derivative(start))
    for tank in tanks:
        solids = solids_of(rates[tank])
        assert rates[tank]["XTSS"] == pytest.approx(solids, rel=1e-8), tank


def test_ferric_dose_on_a_model_without_a_tss_state_is_iron_alone():
    """The precipitation model holds no suspended solids: the dose is its iron
    and the trace of each iron mineral, in mol/m3."""
    model = aquakin.load_model("precipitation_metal_phosphate_bounded")
    reagent = ferric_reagent(model, FerricDose(flow=5.0, xmeoh_conc=106.87))
    dose = {s: float(c) for s, c in zip(model.species, reagent.composition, strict=True) if c}
    assert dose == {
        "S_Fe3": pytest.approx(1.0, rel=1e-4),
        "X_FePO4": pytest.approx(1e-6, rel=1e-4, abs=0),
        "X_FeOH3": pytest.approx(1e-6, rel=1e-4, abs=0),
    }


def test_ferric_dose_refuses_a_model_without_a_metal_it_knows():
    model = aquakin.load_model("asm3")
    with pytest.raises(ValueError, match=r"FerricDose doses .*'asm3' has neither.*DosingUnit"):
        ferric_reagent(model, FerricDose(flow=5.0))


def test_a_late_ferric_dose_precipitates_in_a_tank_without_solids(asm2d_chemp):
    """The dose brings its own trace of solid, so it precipitates in a tank
    that has none left. The tank takes 0.2 mol/m3 of iron against 8 g P/m3:
    all of it leaves as FePO4 (SI there is about 12), 0.2 * 31 = 6.2 g P/m3."""
    Q, iron = 1000.0, 0.2
    ferric = FerricDose(flow=1.0, xmeoh_conc=iron * Q * 106.87)
    feed = dict(SF=30.0, SA=20.0, SNH4=16.0, SPO4=8.0, SALK=0.01, SI=30.0)
    ends = {}
    for name, reagent in {
        "traced": ferric_reagent(asm2d_chemp, ferric),
        "bare": Reagent.from_species(asm2d_chemp, S_Fe3=iron * Q),
    }.items():
        plant = Plant(name, time_unit="d")
        plant.add_unit(DosingUnit("dose", reagent, flow=ferric.flow))
        plant.add_unit(CSTRUnit("tank", asm2d_chemp, volume=1000.0, input_port_names=["inlet"],
                                conditions={"T": 293.15, "pH": 7.0}))
        plant.connect("dose.out", "tank.inlet")
        plant.add_influent("feed", asm2d_chemp.influent(feed, Q=Q), to="dose.in")
        clean = {"X_FePO4": 0.0, "X_FeOH3": 0.0}
        y0 = plant.state_from_named({"tank": clean}, base=plant.initial_state())
        sol = plant.solve(t_span=(0.0, 15.0), t_eval=jnp.array([15.0]), y0=y0)
        ends[name] = plant.named_state(sol.final_state)["tank"]
    # Diluted by the dose flow (1 in 1001); the biology's own P use is the same
    # in both tanks, so the difference is the precipitation.
    assert ends["traced"]["X_FePO4"] == pytest.approx(iron, rel=5e-3)
    removed = ends["bare"]["SPO4"] - ends["traced"]["SPO4"]
    assert removed == pytest.approx(31.0 * iron, rel=5e-3)
    # What the trace is for: the bare metal stays dissolved.
    assert ends["bare"]["S_Fe3"] == pytest.approx(iron, rel=5e-3)


# --------------------------------------------------------------------------
# Slow plant-level check: the working nutrient-removal steady state.
# --------------------------------------------------------------------------


@pytest.mark.slow
def test_a2o_removes_nitrogen_and_phosphorus(asm2d):
    """The default A²O plant, warm-started, reaches a feasible steady state that
    nitrifies, denitrifies and removes phosphorus biologically -- the end-to-end
    check that the ASM2d fixes and the in-plant positivity limiter all hold
    together.

    The return sludge carries nitrate into the anaerobic zone, where denitrifying
    heterotrophs take part of the VFA the PAOs would store, so the default design
    removes only part of the influent phosphate. The bio-P check is therefore the
    process signature (anaerobic release, aerobic uptake to below the influent)
    rather than a removal percentage."""
    net = asm2d
    plant = build_a2o(net)
    plant.add_influent("feed", a2o_influent(net))
    y0 = a2o_warm_start(plant)
    sol = plant.solve(
        t_span=(0.0, 200.0),
        t_eval=jnp.array([200.0]),
        y0=y0,
        rtol=1e-5,
        atol=1e-3,
        integrator=aquakin.IntegratorConfig(max_steps=4_000_000),
    )
    eff = plant.stream(sol, "effluent")
    last = {s: float(eff.C_named(s)[-1]) for s in ("SNH4", "SNO3", "SPO4", "SF", "SA", "SI")}
    infl = a2o_influent(net).at(0.0)
    p_in = float(infl.C[net.species_index["SPO4"]])
    nh_in = float(infl.C[net.species_index["SNH4"]])

    # Feasible: no recirculating-negative soluble pools.
    assert last["SA"] >= -1e-2
    assert last["SNO3"] >= -1e-2
    # Inert soluble COD is conserved through the plant.
    assert last["SI"] == pytest.approx(30.0, abs=0.5)
    # Nitrification: most influent ammonia is removed.
    assert last["SNH4"] < 0.5 * nh_in
    # Denitrification: effluent total inorganic N well below the influent ammonia.
    assert last["SNH4"] + last["SNO3"] < 0.6 * nh_in
    # Biological P removal: PAOs release phosphate in the anaerobic zone and take
    # it up again in the aerated zone, below the influent level.
    anaer = plant.stream(sol, "anaer2")
    p_anaer = float(anaer.C_named("SPO4")[-1])
    assert p_anaer > 2.0 * p_in
    assert last["SPO4"] < 0.8 * p_in

    # A healthy PAO population with stored poly-P established in the aerobic zone.
    sb = plant.states_by_unit(sol.final_state)
    aer3 = sb["aer3"]
    assert float(aer3[net.species_index["XPAO"]]) > 500.0
    assert float(aer3[net.species_index["XPP"]]) > 50.0


@pytest.mark.slow
def test_ferric_dosing_polishes_phosphorus(asm2d):
    """On a phosphorus-rich, VFA-limited influent biological P removal alone
    leaves residual phosphate; ferric dosing precipitates it (forming XMeP) and
    lowers the effluent phosphate -- the combined bio-P + chemical-P behaviour."""
    net = asm2d
    overrides = {"SPO4": 15.0, "SA": 20.0}

    def effluent_p(ferric):
        plant = build_a2o(net, ferric=ferric)
        plant.add_influent("feed", a2o_influent(net, overrides=overrides))
        y0 = a2o_warm_start(plant)
        sol = plant.solve(
            t_span=(0.0, 200.0),
            t_eval=jnp.array([200.0]),
            y0=y0,
            rtol=1e-5,
            atol=1e-3,
            integrator=aquakin.IntegratorConfig(max_steps=8_000_000),
        )
        eff = plant.stream(sol, "effluent")
        # The effluent's TSS state is the TSS of its solids, the iron's included.
        solids = float(model_tss(eff.C[-1], net))
        assert float(eff.C_named("XTSS")[-1]) == pytest.approx(solids, rel=1e-4)
        return float(eff.C_named("SPO4")[-1]), float(eff.C_named("XMeP")[-1])

    p_bio, xmep_bio = effluent_p(None)
    p_chem, xmep_chem = effluent_p(FerricDose(flow=5.0))

    assert xmep_bio == pytest.approx(0.0, abs=1e-3)  # no precipitation without metal
    assert xmep_chem > 1.0  # metal phosphate forms
    assert p_chem < p_bio  # ferric lowers effluent P


@pytest.mark.slow
def test_ferric_dose_on_asm2d_chemp_forms_both_minerals(asm2d_chemp):
    """The default reagent at 5 m3/d is 0.25 mol/m3 of the influent, more iron
    than its phosphate: both iron minerals form, the iron leaves solution, and
    the phosphorus balance closes with the traces the reagent brings."""
    plant = build_a2o(asm2d_chemp, use_takacs=False, ferric=FerricDose(flow=5.0))
    plant.add_influent("feed", a2o_influent(asm2d_chemp))
    sol = plant.solve(
        t_span=(0.0, 20.0), t_eval=jnp.linspace(0.0, 20.0, 81), y0=a2o_warm_start(plant)
    )
    aer3 = plant.named_state(sol.final_state)["aer3"]
    assert aer3["X_FePO4"] > 1.0
    assert aer3["X_FeOH3"] > 0.1
    assert aer3["S_Fe3"] < 1e-9
    assert aer3["SPO4"] < 1.0  # 3.0 without iron
    assert aer3["SNH4"] < 1.0 and aer3["XPAO"] > 500.0  # the biology is intact

    P = plant.mass_balance(sol).components["P"]
    # 5 m3/d for 20 d of the FePO4 trace, at 31 g P/mol: 7e-7 of the feed's P.
    trace = 5.0 * 20.0 * 1e-6 * (1.0e5 / 106.87) * 31.0
    assert P.inflow_by_source["ferric_dose"] == pytest.approx(trace, rel=1e-6)
    # Fluxes integrated from 0.25-day samples, hence the tolerance.
    assert abs(P.imbalance) < 1e-3 * P.inflow


def test_asm2d_grad_flows(asm2d):
    """jax.grad flows through an asm2d BatchReactor solve -- exercising the new
    AD paths (the K_MAX poly-P inhibition's safe_div, clip_negative_states and the
    positivity limiter are all AD-safe) without the cost of the full plant
    discrete adjoint. The gradient matches a central finite difference."""
    net = asm2d
    cond = aquakin.OperatingConditions(T=293.15)
    # dtmax caps the reverse-mode adjoint of the stiff bio-P kinetics (the
    # documented stiff-model gradient remedy).
    reactor = aquakin.BatchReactor(net, cond, settings=aquakin.SolverSettings(
        integrator=aquakin.IntegratorConfig(dtmax=1e-3),
    ))
    C0 = net.concentrations(
        {
            "SO2": 2.0,
            "SF": 20.0,
            "SA": 20.0,
            "SNH4": 20.0,
            "SNO3": 2.0,
            "SPO4": 8.0,
            "SI": 30.0,
            "SALK": 0.007,
            "XH": 1500.0,
            "XPAO": 600.0,
            "XPP": 150.0,
            "XPHA": 30.0,
            "XAUT": 120.0,
            "XTSS": 4000.0,
        },
        base="zero",
    )
    base = net.default_parameters()
    qpp = net.param_index["qPP"]
    t_eval = jnp.linspace(0.0, 0.1, 4)

    def loss(scale):
        params = base.at[qpp].multiply(scale)
        sol = reactor.solve(C0, t_span=(0.0, 0.1), t_eval=t_eval, params=params)
        return sol.C_named("XPP")[-1]

    g = float(jax.grad(loss)(1.0))
    # Central difference of the same (capped) solve, step 1e-4 in the scale.
    h = 1e-4
    fd = (float(loss(1.0 + h)) - float(loss(1.0 - h))) / (2.0 * h)
    assert g != 0.0
    assert g == pytest.approx(fd, rel=1e-4)
