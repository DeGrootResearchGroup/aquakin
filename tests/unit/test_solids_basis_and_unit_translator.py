"""Solids units that convert their g/m3 constants, and the automatic
unit-scaling translator.

Each test describes one physical system twice, with a model declaring its
species in g/m3 and a copy declaring some of them in kg/m3, and checks the two
agree once the units are accounted for.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from aquakin.plant import CSTRUnit, MixerUnit, Plant, UnitScalingTranslator, WiringError
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.separators import IdealThickener
from aquakin.plant.streams import Stream
from aquakin.plant.takacs import TakacsClarifier
from aquakin.plant.translators import IdentityTranslator, unit_scaling

# The species the conftest fixture ``asm1_kg`` declares in kgCOD/m3.
KG_SPECIES = ("SI", "SS", "XI", "XS", "XB_H", "XB_A", "XP")


def _to_kg(asm1, asm1_kg, C):
    """``C`` (in ASM1's units) expressed in ``asm1_kg``'s."""
    return UnitScalingTranslator(asm1, asm1_kg).translate(C)


# ----- the thickener ------------------------------------------------------------


def test_thickener_reaches_the_same_target_from_kg_per_m3(asm1, asm1_kg):
    C_g = asm1.concentrations({"XS": 2000.0, "XB_H": 3000.0, "XI": 1000.0, "SS": 10.0})
    C_k = _to_kg(asm1, asm1_kg, C_g)
    out_g = IdealThickener("t", asm1, target_tss_percent=7.0).compute_outputs(
        0.0, None, {"inlet": Stream(Q=100.0, C=C_g, model=asm1)}, None
    )
    out_k = IdealThickener("t", asm1_kg, target_tss_percent=7.0).compute_outputs(
        0.0, None, {"inlet": Stream(Q=100.0, C=C_k, model=asm1_kg)}, None
    )
    for port in ("underflow", "overflow"):
        np.testing.assert_allclose(out_k[port].Q, out_g[port].Q, rtol=1e-12)
        np.testing.assert_allclose(out_k[port].C, _to_kg(asm1, asm1_kg, out_g[port].C), rtol=1e-12)
    assert float(out_g["underflow"].Q) < 100.0  # it did thicken


def test_thickener_reports_solids_declared_in_moles(asm1):
    # Moles cannot be put on a g/m3 basis: the species is used as if in g/m3
    # and the plant's unit audit reports it.
    molar = dataclasses.replace(asm1, species_units={**asm1.species_units, "XS": "mol/m3"})
    th = IdealThickener("t", molar, target_tss_percent=7.0)
    assert th.assumed_units() == {"XS": "g/m3"}
    plant = Plant("th", time_unit="d")
    plant.add_unit(th)
    plant.add_influent("feed", molar.influent(Q=1.0), to="t")
    (err,) = plant.check_units(include_models=False).errors
    assert "'XS'" in err.detail and "mol/m3" in err.detail


def test_thickener_on_shipped_units_is_unchanged(asm1):
    th = IdealThickener("t", asm1, target_tss_percent=7.0)
    assert set(np.unique(np.asarray(th._tss_vec))) <= {0.0, 0.75}
    assert th.assumed_units() == {}


# ----- the Takács settler -------------------------------------------------------


def _settler_plant(model, C, mode):
    plant = Plant(f"settler_{model.name}", time_unit="d")
    plant.add_unit(
        TakacsClarifier(
            "settler",
            model,
            area=1500.0,
            height=4.0,
            underflow_Q=18000.0,
            composition_mode=mode,
        )
    )
    feed = InfluentSeries.constant(model, Q=36000.0)
    feed = dataclasses.replace(feed, C=np.tile(np.asarray(C), (2, 1)))
    plant.add_influent("feed", feed, to="settler")
    return plant


@pytest.mark.parametrize("mode", ["per_species", "lumped_tss"])
def test_settler_with_default_parameters_settles_kg_per_m3_alike(asm1, asm1_kg, mode):
    C_g = asm1.concentrations(
        {"XS": 300.0, "XB_H": 2500.0, "XB_A": 150.0, "XI": 1200.0, "XP": 450.0, "SS": 5.0}
    )
    C_k = _to_kg(asm1, asm1_kg, C_g)
    grams = _settler_plant(asm1, C_g, mode)
    kilos = _settler_plant(asm1_kg, C_k, mode)
    y_g = grams.initial_state()
    settler = grams.units["settler"]
    if mode == "per_species":
        # Each layer holds the particulates in the model's own units.
        part_scale = np.asarray(
            [0.001 if sp in KG_SPECIES else 1.0 for sp in settler.particulate_species]
        )
        scale = np.tile(part_scale, settler.n_layers)
    else:
        # Each layer holds the TSS, in g/m3 either way.
        scale = np.ones(settler.n_layers)
    y_k = np.asarray(y_g) * scale
    d_g = np.asarray(grams.derivative(y_g))
    d_k = np.asarray(kilos.derivative(y_k))
    assert np.any(d_g != 0.0)
    np.testing.assert_allclose(d_k, d_g * scale, rtol=1e-9, atol=1e-12)
    # The outlets carry the same solids, in each model's units.
    out_g = grams.outputs_at(0.0, y_g)
    out_k = kilos.outputs_at(0.0, y_k)
    for port in ("overflow", "underflow"):
        np.testing.assert_allclose(
            out_k[("settler", port)].C,
            _to_kg(asm1, asm1_kg, out_g[("settler", port)].C),
            rtol=1e-9,
            atol=1e-15,
        )


def test_settler_with_own_parameters_keeps_the_model_basis(asm1_kg):
    own = dict(v0=0.474, vmax=0.25, rh=0.576, rp=2.86, fns=2.28e-3, X_threshold=3.0)
    settler = TakacsClarifier(
        "s", asm1_kg, area=1500.0, height=4.0, underflow_Q=1.0e4, settling_params=own
    )
    default = TakacsClarifier("d", asm1_kg, area=1500.0, height=4.0, underflow_Q=1.0e4)
    factors = dict(zip(settler.particulate_species, settler._part_tss_factors, strict=True))
    converted = dict(zip(default.particulate_species, default._part_tss_factors, strict=True))
    assert factors["XS"] == pytest.approx(0.75)
    assert converted["XS"] == pytest.approx(750.0)


def test_settler_reports_solids_declared_in_moles(asm1):
    molar = dataclasses.replace(asm1, species_units={**asm1.species_units, "XB_H": "mol/m3"})
    settler = TakacsClarifier("s", molar, area=1500.0, height=4.0, underflow_Q=1.0e4)
    assert settler.assumed_units() == {"XB_H": "g/m3"}
    own = dict(v0=474.0, vmax=250.0, rh=5.7e-4, rp=2.86e-3, fns=2.28e-3, X_threshold=3000.0)
    mine = TakacsClarifier(
        "m", molar, area=1500.0, height=4.0, underflow_Q=1.0e4, settling_params=own
    )
    assert mine.assumed_units() == {}


def test_settler_takes_factors_per_model_unit_as_given(asm1, asm1_kg):
    """With ``tss_factors_per_model_unit``, each factor is already g TSS per
    unit of its species as the model declares it: the settler applies it as
    given (no x1000 for a kg/m3 species) and reports no solid declared in moles
    as assumed to be in g/m3."""
    given = {"XS": 0.75, "XB_H": 113.0}
    molar = dataclasses.replace(asm1_kg, species_units={**asm1_kg.species_units, "XB_H": "mol/m3"})
    kwargs = dict(area=1500.0, height=4.0, underflow_Q=1.0e4, tss_factors=given)
    per_unit = TakacsClarifier("u", molar, tss_factors_per_model_unit=True, **kwargs)
    per_gram = TakacsClarifier("g", molar, **kwargs)
    used = dict(zip(per_unit.particulate_species, per_unit._part_tss_factors, strict=True))
    scaled = dict(zip(per_gram.particulate_species, per_gram._part_tss_factors, strict=True))
    assert (used["XS"], used["XB_H"]) == (0.75, 113.0)
    assert scaled["XS"] == pytest.approx(750.0, rel=1e-12)
    assert per_unit.assumed_units() == {}
    assert per_gram.assumed_units() == {"XB_H": "g/m3"}


# ----- the unit-scaling translator ------------------------------------------------


def test_unit_scaling_factors(asm1, asm1_kg):
    scale = np.asarray(unit_scaling(asm1_kg, asm1))
    for i, sp in enumerate(asm1.species):
        assert scale[i] == (1000.0 if sp in KG_SPECIES else 1.0)
    assert unit_scaling(asm1, asm1) is None
    # Spellings of one unit need no scaling.
    mg = dataclasses.replace(asm1, species_units={**asm1.species_units, "SS": "mg/L"})
    assert unit_scaling(mg, asm1) is None
    C = asm1.default_concentrations()
    assert UnitScalingTranslator(mg, asm1).translate(C) is C


def test_unit_scaling_refuses_what_it_cannot_match(asm1, tmp_path):
    molar = dataclasses.replace(asm1, species_units={**asm1.species_units, "SNH": "mol/m3"})
    with pytest.raises(ValueError, match="species 'SNH'"):
        unit_scaling(molar, asm1)
    blank = dataclasses.replace(asm1, species_units={**asm1.species_units, "SNH": ""})
    with pytest.raises(ValueError, match="cannot be read"):
        unit_scaling(blank, asm1)
    reordered = dataclasses.replace(asm1, species=list(reversed(asm1.species)))
    with pytest.raises(ValueError, match="same species in the same order"):
        unit_scaling(reordered, asm1)


def test_translator_coupling_is_diagonal(asm1, asm1_kg):
    pattern = UnitScalingTranslator(asm1_kg, asm1).coupling_pattern()
    assert np.array_equal(pattern, np.eye(asm1.n_species, dtype=bool))


# ----- the plant inserts it -----------------------------------------------------------


def _mixer(name, model):
    return MixerUnit(name=name, input_port_names=["a"], model=model)


def test_connect_converts_between_unit_bases(asm1, asm1_kg):
    plant = Plant("mixed_units", time_unit="d")
    plant.add_unit(_mixer("g_side", asm1))
    plant.add_unit(_mixer("kg_side", asm1_kg))
    plant.add_influent("feed", asm1.influent({"XS": 200.0, "SNH": 25.0}, Q=100.0), to="g_side")
    plant.connect("g_side", "kg_side")
    translator = plant.connections[-1].translator
    assert isinstance(translator, UnitScalingTranslator)
    out = plant.outputs_at(0.0, plant.initial_state())
    C_kg = np.asarray(out[("kg_side", "out")].C)
    assert C_kg[asm1.species_index["XS"]] == pytest.approx(0.2)
    assert C_kg[asm1.species_index["SNH"]] == pytest.approx(25.0)


def test_add_influent_converts_into_a_unit_on_another_basis(asm1, asm1_kg):
    plant = Plant("kg_feed", time_unit="d")
    plant.add_unit(_mixer("kg_side", asm1_kg))
    plant.add_influent("feed", asm1.influent({"XS": 200.0}, Q=100.0), to="kg_side")
    assert isinstance(plant.connections[-1].translator, UnitScalingTranslator)
    out = plant.outputs_at(0.0, plant.initial_state())
    assert float(out[("kg_side", "out")].C[asm1.species_index["XS"]]) == pytest.approx(0.2)


def test_connect_rejects_unconvertible_bases(asm1):
    molar = dataclasses.replace(
        asm1, name="asm1_molar", species_units={**asm1.species_units, "SNH": "mol/m3"}
    )
    plant = Plant("bad", time_unit="d")
    plant.add_unit(_mixer("g_side", asm1))
    plant.add_unit(_mixer("mol_side", molar))
    with pytest.raises(WiringError, match="cannot be converted"):
        plant.connect("g_side", "mol_side")


def test_identical_units_keep_the_instance_check(asm1):
    # Two instances of one model with identical units are still a mistake to
    # flag, not something to scale.
    twin = dataclasses.replace(asm1)
    plant = Plant("twins", time_unit="d")
    plant.add_unit(_mixer("a", asm1))
    plant.add_unit(_mixer("b", twin))
    with pytest.raises(ValueError, match="different \\*instances\\*"):
        plant.connect("a", "b")
    same = Plant("same", time_unit="d")
    same.add_unit(_mixer("a", asm1))
    same.add_unit(_mixer("b", asm1))
    same.connect("a", "b")
    assert isinstance(same.connections[-1].translator, IdentityTranslator)


def test_converted_connection_in_a_reactor_plant_solves(asm1, asm1_kg):
    # A g/m3 front end feeding a kg/m3 tank: the plant solves and the tank's
    # inflow is the front end's composition in kg.
    plant = Plant("front_end", time_unit="d")
    plant.add_unit(_mixer("front", asm1))
    plant.add_unit(
        CSTRUnit(
            "tank",
            asm1_kg,
            volume=10.0,
            input_port_names=["inlet"],
            conditions=asm1_kg.condition_defaults(),
        )
    )
    plant.add_influent("feed", asm1.influent({"SI": 30.0}, Q=1000.0), to="front")
    plant.connect("front", "tank")
    sol = plant.solve(t_span=(0.0, 1.0), t_eval=np.array([1.0]))
    # SI is inert: after 100 residence times the tank holds the feed's 30 g/m3
    # as 0.03 kg/m3.
    assert sol.C_named("tank", "SI")[-1] == pytest.approx(0.03, rel=1e-6)


@pytest.mark.parametrize("recycle_tol", [1e-8, None])
def test_converted_connection_inside_a_recycle_loop(asm1, asm1_kg, recycle_tol):
    # A stateless loop (mixer in g/m3, splitter in kg/m3) is resolved exactly by
    # both recycle solvers: the loop's fixed point is the feed composition.
    from aquakin.plant import RatioSplitter

    plant = Plant("loop", time_unit="d", recycle_tol=recycle_tol)
    plant.add_unit(MixerUnit(name="mix", input_port_names=["feed", "rec"], model=asm1))
    plant.add_unit(
        RatioSplitter(name="split", model=asm1_kg, output_port_ratios={"out": 0.2, "rec": 0.8})
    )
    plant.add_influent("feed", asm1.influent({"SI": 30.0}, Q=100.0), to="mix.feed")
    plant.connect("mix", "split")
    plant.connect("split.rec", "mix.rec")
    out = plant.outputs_at(0.0, plant.initial_state())
    i = asm1.species_index["SI"]
    assert float(out[("mix", "out")].C[i]) == pytest.approx(30.0, rel=1e-10)
    assert float(out[("split", "out")].C[i]) == pytest.approx(0.03, rel=1e-10)


# ----- plant metrics on a g/m3 basis ----------------------------------------------
#
# The benchmark weights and the g -> kg loads are per g/m3, so each metric must
# give the same number for one physical plant whatever unit its model declares.
# The solutions below are built from states, with no solve: the metrics read
# saved states, so two points (the second 20% higher) are enough.

_BSM1_FEED = {
    "SI": 30.0,
    "SS": 69.5,
    "XI": 51.2,
    "XS": 202.32,
    "XB_H": 28.17,
    "SNH": 31.56,
    "SND": 6.95,
    "XND": 10.59,
    "SALK": 7.0,
}
_TANKS = [f"tank{i}" for i in range(1, 6)]


def _two_point_solution(plant, states):
    """A solution of ``plant`` at t = 0 with the tanks at ``states`` and at t = 1
    with them 20% higher."""
    import jax.numpy as jnp

    from aquakin.plant.results import PlantSolution

    y0 = plant.initial_state(overrides=states)
    y1 = plant.initial_state(overrides={n: 1.2 * c for n, c in states.items()})
    return PlantSolution(t=jnp.asarray([0.0, 1.0]), state=jnp.stack([y0, y1]), plant=plant, params=plant.default_parameters())


@pytest.fixture(scope="module")
def bsm1_g_and_kg(asm1, asm1_kg):
    """``{model name: (plant, solution)}``: BSM1 (ideal clarifier) at its warm
    start, on ASM1 and on ``asm1_kg``, holding the same physical plant."""
    from aquakin.plant.bsm import bsm1_warm_start, build_bsm1
    from aquakin.plant.bsm.bsm1 import BSM1_Q_AVG

    out = {}
    warm = None
    for model in (asm1, asm1_kg):
        plant = build_bsm1(model=model, wastage_flow=385.0, use_takacs=False)
        feed = _to_kg(asm1, model, asm1.concentrations(_BSM1_FEED))
        influent = model.influent(dict(zip(model.species, feed, strict=True)), Q=BSM1_Q_AVG)
        plant.add_influent("feed", influent, to="inlet_mix.fresh")
        if warm is None:
            warm = plant.states_by_unit(bsm1_warm_start(plant))
        states = {n: _to_kg(asm1, model, warm[n]) for n in _TANKS}
        out[model.name] = (plant, _two_point_solution(plant, states))
    return out


def test_tkn_and_eqi_read_kg_per_m3_alike(asm1, asm1_kg):
    """TKN (in SNH's unit) and the EQI (kg/d) of one effluent are the same whether
    the biomass is declared in g or kg COD/m3; TKN once added the kg biomass's
    N-fraction 1000 times too small."""
    import jax.numpy as jnp

    from aquakin.plant.metrics import derived_TKN, effluent_quality_index

    C = asm1.concentrations(_BSM1_FEED, base="zero")
    C_traj = jnp.stack([C, 1.2 * C])
    C_kg = jnp.stack([_to_kg(asm1, asm1_kg, c) for c in C_traj])
    t, Q = jnp.asarray([0.0, 1.0]), jnp.asarray([100.0, 120.0])
    np.testing.assert_allclose(derived_TKN(C_kg, asm1_kg), derived_TKN(C_traj, asm1), rtol=1e-12)
    # By hand: SNH + SND + XND + i_XB XB_H + i_XP XI (no autotrophs or XP).
    tkn = 31.56 + 6.95 + 10.59 + 0.086 * 28.17 + 0.06 * 51.2
    assert float(derived_TKN(C_kg, asm1_kg)[0]) == pytest.approx(tkn, rel=1e-12)
    assert effluent_quality_index(t, C_kg, Q, asm1_kg) == pytest.approx(
        effluent_quality_index(t, C_traj, Q, asm1), rel=1e-12
    )


def test_sludge_metrics_read_kg_per_m3_alike(bsm1_g_and_kg):
    """The SRT, solids masses and loads of one plant agree between the g and kg
    models; the SRT once divided the reactors' kg/m3 solids by the effluent's."""
    from aquakin.plant.design import sludge_metrics

    g, kg = (sludge_metrics(*bsm1_g_and_kg[name]) for name in ("asm1", "asm1_kg"))
    for field in (
        "SRT",
        "FM",
        "mlss",
        "solids_inventory",
        "solids_wasted",
        "solids_effluent",
        "influent_bod_load",
    ):
        assert getattr(kg, field) == pytest.approx(getattr(g, field), rel=1e-12), field


def test_sludge_production_reads_kg_per_m3_alike(bsm1_g_and_kg):
    """The evaluation's sludge production (kg TSS/d) is the same for the g and kg
    models, and is the wasted solids of ``sludge_metrics`` plus the 20 % the
    tanks' solids grow in the day."""
    from aquakin.plant.design import sludge_metrics
    from aquakin.plant.performance import evaluate_plant

    g, kg = (evaluate_plant(*bsm1_g_and_kg[name]).sludge for name in ("asm1", "asm1_kg"))
    assert kg["production"] == pytest.approx(g["production"], rel=1e-12)
    wasted = sludge_metrics(*bsm1_g_and_kg["asm1"]).solids_wasted
    assert g["wasted"] == pytest.approx(wasted, rel=1e-12)
    plant, sol = bsm1_g_and_kg["asm1"]
    solids = ("XS", "XI", "XB_H", "XB_A", "XP")
    held = sum(plant.units[n].volume * sol.C_named(n, sp)[0] * 0.75 for n in _TANKS for sp in solids)
    assert g["production"] - g["wasted"] == pytest.approx(0.2 * float(held) * 1e-3, rel=1e-12)


@pytest.mark.parametrize("kla_ratio", [None, 1.0], ids=["in_solve", "estimated"])
def test_n2o_emission_reads_kg_per_m3_alike(asmn_n2o, kla_ratio):
    """The direct N2O emission (kg N/d) of one plant is the same with dissolved
    N2O declared in g or kg N/m3, from the in-solve transfer and from the
    estimate alike; both once read the kg/m3 state as g/m3."""
    from aquakin.plant import Aeration
    from aquakin.plant.bsm import build_bsm1, direct_n2o_emission

    asmn_kg = dataclasses.replace(
        asmn_n2o,
        name="asmn_n2o_kg",
        species_units={**asmn_n2o.species_units, "SN2O": "kgN/m3"},
    )
    warm = asmn_n2o.concentrations(
        {"XB_H": 2500.0, "XB_AOB": 120.0, "SO": 1.0, "SNH": 3.0, "SN2O": 0.5, "SALK": 5.0}
    )
    emission = {}
    for model in (asmn_n2o, asmn_kg):
        aeration = {
            f"tank{i}": Aeration(do_setpoint=2.0, stripped={"SN2O": 1.0}) for i in (3, 4, 5)
        }
        plant = build_bsm1(model=model, aeration=aeration, use_takacs=False)
        plant.add_influent("feed", model.influent({"SNH": 30.0}, Q=100.0), to=plant.influent_endpoint)
        state = _to_kg(asmn_n2o, model, warm)
        sol = _two_point_solution(plant, dict.fromkeys(_TANKS, state))
        params = plant.default_parameters()
        emission[model.name] = direct_n2o_emission(plant, sol, params, kla_ratio=kla_ratio)
    assert emission["asmn_n2o"] > 0.0
    assert emission["asmn_n2o_kg"] == pytest.approx(emission["asmn_n2o"], rel=1e-12)


def test_dosed_cod_reads_kg_per_m3_alike(asm1, asm1_kg):
    """A carbon source of 400 kg COD/m3 dosed at 2 m3/d is 800 kg COD/d whether
    the reagent's SS is declared in g or kg COD/m3."""
    from types import SimpleNamespace

    import jax.numpy as jnp

    from aquakin.plant.dosing import dosed_cod

    def dosed(model, ss):
        composition = jnp.zeros(model.n_species).at[model.species_index["SS"]].set(ss)
        unit = SimpleNamespace(
            reagent=SimpleNamespace(composition=composition),
            model=model,
            required_signals=(),
            dose_flow=lambda signals, params=None: jnp.asarray(2.0),
        )
        return dosed_cod(SimpleNamespace(units={"carbon": unit}), None, jnp.asarray([0.0, 1.0]), None)

    assert dosed(asm1, 400_000.0) == pytest.approx(800.0, rel=1e-12)
    assert dosed(asm1_kg, 400.0) == pytest.approx(800.0, rel=1e-12)


def test_composition_content_reads_kg_per_m3_alike(asm1, asm1_kg):
    """COD and N content of one state agree between the g and kg models; the kg
    biomass's content was once read per g COD, 1000 times too small."""
    from aquakin.utils.composition import canonical_content

    C = asm1.concentrations(_BSM1_FEED, base="zero")
    C_kg = _to_kg(asm1, asm1_kg, C)
    for component in ("COD", "N"):
        g = float(canonical_content(asm1, component) @ C)
        kg = float(canonical_content(asm1_kg, component) @ C_kg)
        assert kg == pytest.approx(g, rel=1e-12), component


def test_performance_report_reads_kg_per_m3_alike(bsm1_g_and_kg):
    """The effluent's COD, TKN and TN (value, unit and load) are the same whether
    the biomass is declared in g or kg COD/m3 (BSM1's TKN once read 2.06 for
    4.14 g N/m3), and a species channel in kg COD/m3 has its load in kg COD/d."""
    from aquakin.plant.performance import EvaluationSettings, evaluate_plant

    settings = EvaluationSettings(
        channels=("COD", "TKN", "TN", "XB_H"), roles={"effluent": "clarifier.overflow"}
    )
    g, kg = (
        evaluate_plant(*bsm1_g_and_kg[name], settings=settings).effluent
        for name in ("asm1", "asm1_kg")
    )
    for channel in ("COD", "TKN", "TN"):
        assert kg[channel]["mean"] == pytest.approx(g[channel]["mean"], rel=1e-12), channel
        assert kg[channel]["load"] == pytest.approx(g[channel]["load"], rel=1e-12), channel
        assert kg[channel]["unit"] == g[channel]["unit"], channel
    assert g["TKN"]["mean"] == pytest.approx(4.1375, abs=1e-4)
    assert kg["XB_H"]["load"] == pytest.approx(g["XB_H"]["load"], rel=1e-12)
    assert (kg["XB_H"]["unit"], kg["XB_H"]["load_unit"]) == ("kgCOD/m³", "kgCOD/d")


def test_content_refuses_a_species_in_another_quantity(adm1):
    """ADM1 states S_IN's nitrogen per kmol: a copy declaring S_IN in g N/m3
    cannot read it, and says which species to declare differently. S_IN carries
    no COD, so the COD content is still given."""
    from aquakin.utils.composition import canonical_content

    grams = dataclasses.replace(adm1, species_units={**adm1.species_units, "S_IN": "gN/m3"})
    with pytest.raises(ValueError, match=r"declares S_IN in 'gN/m3'.*stated per 'kmolN/m³'"):
        canonical_content(grams, "N")
    np.testing.assert_array_equal(canonical_content(grams, "COD"), canonical_content(adm1, "COD"))


def test_content_without_a_base_is_read_per_gram(asm1):
    """A model with no shipped base states its content per g/m3: a species in a
    volume ratio cannot carry COD, but may list it at zero."""
    from aquakin.utils.composition import canonical_content

    custom = dataclasses.replace(
        asm1, name="custom", species_units={**asm1.species_units, "SI": "m3/m3"}
    )
    with pytest.raises(ValueError, match=r"declares SI in 'm3/m3'.*stated per g/m3 or mol/m3"):
        canonical_content(custom, "COD", {"SI": {"COD": 1.0}})
    np.testing.assert_array_equal(
        canonical_content(custom, "COD", {"SI": {"COD": 0.0}, "SS": {"COD": 1.0}}),
        np.eye(custom.n_species)[custom.species_index["SS"]],
    )
