"""The set-up of the comparison of BSM2 on one model with BSM2 on two
(``examples/plantwide/bsm2``): the two plants differ only where the comparison's
protocol says, and COD and nitrogen are kept wherever a composition is carried
from one model to another. Nothing here solves a plant or compares the models'
results.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.core.model import CompiledModel
from aquakin.plant.bsm.bsm2 import (
    BSM2_ASM1_PARAMETERS,
    BSM2_CARBON_CONC,
    BSM2_CARBON_FLOW,
    bsm2_asm1_model,
    bsm2_asm1_parameter_vector,
)
from aquakin.plant.influent import InfluentSeries, load_bsm2_influent
from aquakin.plant.interfaces import ADM1toASM1, ASM1toADM1
from aquakin.plant.streams import FEED_T_SCALAR
from tests.validation.bsm2_digester_reference import REFERENCE_SS, state_vector

sys.path.insert(0, str(Path(__file__).parents[2] / "examples" / "plantwide" / "bsm2"))
import bsm2_plants as study

# The unit settings the one-model plant may give otherwise than BSM2: the model
# and the names of its species, and what the core reads or strips besides.
MAY_DIFFER = {
    "model", "settling_species", "tss_species", "particulate_species", "tss_factors",
    "reagent", "conditions", "aeration",
}  # fmt: skip


@pytest.fixture(scope="module")
def plants():
    shipped, params = study.two_model_plant()
    core = study.load_core()
    return shipped, params, study.on_one_model(shipped, core), core


def _public(obj):
    return {
        f.name: getattr(obj, f.name)
        for f in dataclasses.fields(obj)
        if f.init and not f.name.startswith("_")
    }


def test_every_unit_setting_is_bsm2s_but_for_the_listed_ones(plants):
    shipped, _, one, _ = plants
    assert list(one.units) == list(shipped.units)
    for name, unit in shipped.units.items():
        if name == "digester":
            continue
        other = one.units[name]
        assert type(other) is type(unit)
        mine, theirs = _public(other), _public(unit)
        differ = {k for k in theirs if k not in MAY_DIFFER and mine[k] != theirs[k]}
        assert not differ, f"{name}: {differ}"


def test_the_listed_settings_differ_only_as_the_protocol_says(plants):
    shipped, _, one, _ = plants
    for i in range(1, 6):
        a, b = shipped.units[f"tank{i}"], one.units[f"tank{i}"]
        assert b.conditions == {**a.conditions, "pH": 7.0}
        if a.aeration is None:
            assert b.aeration is None
        else:
            assert b.aeration == dataclasses.replace(a.aeration, species="SO2", stripped="model")
    settler = one.units["settler"]
    assert set(settler.tss_factors) == set(settler.particulate_species)
    assert set(settler.tss_factors.values()) == {0.75}
    assert set(one.units["thickener"].tss_species) == set(settler.particulate_species)


def test_the_digester_has_adm1s_volumes_transfer_and_gas_outlet(plants):
    shipped, params, one, _ = plants
    adm1 = shipped.units["digester"].model
    values = {n: float(adm1.default_parameters()[i]) for n, i in adm1.param_index.items()}
    unit = one.units["digester"]
    assert unit.volume == shipped.units["digester"].volume == 3400.0
    assert (unit.gas_volume, unit.kla, unit.k_p, unit.p_atm) == (
        values["V_gas"], values["kLa"], values["k_P"], values["P_atm"],
    )  # fmt: skip
    assert unit.conditions == {**shipped.units["digester"].conditions, "pH": 7.26}


def test_the_connections_and_named_streams_are_bsm2s(plants):
    shipped, _, one, _ = plants

    def ends(plant):
        return [(c.from_unit, c.from_port, c.to_unit, c.to_port) for c in plant.connections]

    assert ends(one) == ends(shipped)
    assert one.named_streams == shipped.named_streams
    assert (one.influent_endpoint, one.effluent_endpoint) == (
        shipped.influent_endpoint, shipped.effluent_endpoint,
    )  # fmt: skip


def test_the_digested_sludge_returns_unchanged_at_its_feeds_temperature(plants):
    shipped, _, one, core = plants
    (back,) = [c.translator for c in one.connections if c.from_unit == "digester"]
    (theirs,) = [c.translator for c in shipped.connections if c.from_unit == "digester"]
    scalars = {"T": 308.15, FEED_T_SCALAR: 288.0}
    assert back.translate_scalars(dict(scalars)) == {"T": 288.0}
    assert theirs.translate_scalars(dict(scalars)) == {"T": 288.0}
    assert back.translate_scalars({"T": 300.0}) == {"T": 300.0}
    C = core.default_concentrations()
    np.testing.assert_array_equal(back.translate(C), C)


@pytest.mark.parametrize("n_contents", [False, True])
def test_the_influent_keeps_cod_nitrogen_flow_and_temperature(n_contents):
    core = study.load_core(n_contents=n_contents)
    asm1 = bsm2_asm1_model()
    params = bsm2_asm1_parameter_vector(asm1)
    given = load_bsm2_influent("rain", asm1)
    carried = study.influent_on(core, given)
    for component in ("COD", "N"):
        np.testing.assert_allclose(
            study.content(core, carried.C, component),
            study.content(asm1, given.C, component, params),
            rtol=1e-12,
        )
    for name in ("t", "Q", "T"):
        np.testing.assert_array_equal(getattr(carried, name), getattr(given, name))


def test_with_asm1s_nitrogen_contents_the_influent_ammonium_is_nearly_bsm2s():
    """What is left is the soluble organic N that ``SF``, at ``XS``'s content, does
    not hold: SND less the content of SS."""
    asm1 = bsm2_asm1_model()
    core = study.load_core(n_contents=True)
    given = study.constant_influent()
    C = dict(zip(asm1.species, np.asarray(given.C)[0], strict=True))
    ammonium = study.influent_on(core, given).C[0, core.species_index["SNH4"]]
    expected = C["SNH"] + C["SND"] - C["SS"] * C["XND"] / C["XS"]
    assert float(ammonium) == pytest.approx(expected, rel=1e-12)


def test_an_influent_with_too_little_nitrogen_is_refused():
    asm1 = bsm2_asm1_model()
    C = asm1.concentrations({"XS": 1000.0}, base="zero")
    series = InfluentSeries(
        t=jnp.array([0.0, 1.0]), Q=jnp.ones(2), C=jnp.stack([C, C]), model=asm1
    )
    with pytest.raises(ValueError, match="less N than 'plantwide_core' puts"):
        study.influent_on(study.load_core(), series)


def test_the_carbon_dose_has_bsm2s_cod_and_no_nitrogen(plants):
    shipped, params, one, core = plants
    doses = [plant.units["external_carbon"] for plant in (shipped, one)]
    assert [d.flow for d in doses] == [BSM2_CARBON_FLOW] * 2
    for dose in doses:
        neat = dose.reagent.composition
        assert study.content(dose.model, neat, "COD") == pytest.approx(BSM2_CARBON_CONC)
        assert study.content(dose.model, neat, "N") == 0.0


def test_what_the_interfaces_lose_is_nitrogen_gas_and_dissolved_gases(plants):
    """Into the digester BSM2's interface denitrifies the nitrate and drops the N2
    it makes; out of it, it drops the dissolved hydrogen and methane. Beyond those,
    only the inert solids' N moves, by the rounding of ADM1's content (0.00428571
    kmol N/kg COD for ASM1's 0.06 g N/g COD)."""
    shipped, _, _, _ = plants
    asm1 = shipped.units["tank1"].model
    adm1 = shipped.units["digester"].model
    p_asm = bsm2_asm1_parameter_vector(asm1)
    inert_n = 14.0 * float(adm1.default_parameters()[adm1.param_index["N_I"]])
    rounding = BSM2_ASM1_PARAMETERS["i_XP"] - inert_n
    assert 0.0 < rounding < 1e-7
    feed = asm1.concentrations(
        {"SI": 28.0, "SS": 49.0, "XI": 10366.0, "XS": 20386.0, "XB_H": 10159.0,
         "XB_A": 550.0, "XP": 3218.0, "SO": 0.25, "SNO": 1.67, "SNH": 28.9, "SND": 4.7,
         "XND": 906.6, "SALK": 7.15},
        base="zero",
    )  # fmt: skip
    into = ASM1toADM1(asm1, adm1).translate_with_parameters(feed, p_asm, None)
    lost = study.crossing(asm1, feed, adm1, into, (p_asm, None))
    expected = 1.67 + rounding * (10366.0 + 3218.0)
    assert lost["N"]["lost"] == pytest.approx(expected, rel=1e-9)
    assert lost["COD"]["lost"] == pytest.approx(-24.0 / 14.0 * 1.67, rel=1e-9)

    digested = jnp.asarray(state_vector(adm1, {
        k: v for k, v in REFERENCE_SS.items() if not k.startswith("S_gas")
    }))  # fmt: skip
    back = ADM1toASM1(adm1, asm1).translate_with_parameters(digested, None, p_asm)
    lost = study.crossing(adm1, digested, asm1, back, (None, p_asm))
    gases = 1000.0 * (REFERENCE_SS["S_h2"] + REFERENCE_SS["S_ch4"])
    assert lost["COD"]["lost"] == pytest.approx(gases, rel=1e-9)
    expected = -rounding * 1000.0 * REFERENCE_SS["X_I"]
    assert lost["N"]["lost"] == pytest.approx(expected, rel=1e-6)


@pytest.fixture(scope="module")
def split(plants):
    """The one-model plant on two copies of the core, and one on a single copy."""
    shipped, _, _, core = plants
    whole = study.on_one_model(shipped, core)
    halves, none = study.variant(shipped)
    assert none == {}
    for plant in (whole, halves):
        plant.add_influent(
            "feed", study.influent_on(plant.units["tank1"].model, study.constant_influent())
        )
    return whole, halves


def test_two_copies_of_the_core_make_the_same_plant_as_one(split):
    """The explaining runs that change half the plant start from B itself."""
    whole, halves = split
    y = study.warm_start(whole)
    np.testing.assert_array_equal(study.warm_start(halves), y)
    rates = [jax.jit(p.derivative)(y, p.default_parameters()) for p in (whole, halves)]
    # Rounding in the recycle solve: relative to each state's own scale.
    np.testing.assert_allclose(rates[1], rates[0], rtol=1e-9, atol=1e-9)


def test_each_explaining_run_changes_only_its_own_half(plants):
    shipped = plants[0]
    for name, half in (
        ("constants", "core_water_line."),
        ("processes", "core_water_line."),
        ("biomass_inerts", "core_digester."),
    ):
        plant, values = study.variant(shipped, (name,))
        assert values
        assert all(k.startswith(half) for k in values)
        params = study.set_parameters(plant, values)
        moved = np.flatnonzero(np.asarray(params != plant.default_parameters()))
        assert {plant.parameter_names()[i] for i in moved} <= set(values)
    with pytest.raises(ValueError, match="unknown explaining run"):
        study.variant(shipped, ("anything",))


def _at(model: CompiledModel, params, T):
    """The model's constants at temperature ``T``, by name."""
    values = np.asarray(params, dtype=float).copy()
    for index, k, ref_T, _ in model.temperature_corrections:
        values[index] *= np.exp(k * (T - ref_T))
    return dict(zip(model.parameters, values, strict=True))


@pytest.mark.parametrize("T", [283.15, 288.15, 293.15])
def test_the_constants_run_has_asm1s_values_at_every_temperature(plants, T):
    plant, values = study.variant(plants[0], ("constants",))
    water = plant.units["tank1"].model
    params = water.default_parameters()
    for name, value in values.items():
        params = params.at[water.param_index[name.split(".")[1]]].set(value)
    asm1 = bsm2_asm1_model()
    theirs = _at(asm1, bsm2_asm1_parameter_vector(asm1), T)
    mine = _at(water, params, T)
    for core_name, asm1_name in study.ASM1_COUNTERPARTS.items():
        assert mine[core_name] == pytest.approx(theirs[asm1_name], rel=1e-12), core_name
    assert theirs["Y_H"] == BSM2_ASM1_PARAMETERS["Y_H"]


def test_the_variant_models_conserve(plants):
    """The core with ASM1's N contents still closes COD, N and C."""
    core = study.load_core(n_contents=True)
    comp = core.composition()
    S = np.asarray(core.compute_stoich(core.default_parameters()))
    for q in ("COD", "N", "C"):
        weights = np.array([comp.get(s, {}).get(q, 0.0) for s in core.species])
        np.testing.assert_allclose(S @ weights, 0.0, atol=1e-10)
    assert aquakin.load_model_from_file(study.CORE).composition()["XI"]["N"] == 0.02
