"""Inputs that contradict themselves are refused where they are given (#2035).

Each gave a believable result: a balance that closed on a name nobody knows, a
blower of 60 (meant: 60 %) that used a hundredth of the energy. The neighbouring
unusual but possible value is let through each time.
"""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import (
    Aeration,
    AerationSystem,
    CSTRUnit,
    InfluentExpression,
    InfluentSeries,
    Plant,
    characterize_influent,
)
from aquakin.plant.characterize import fractionate
from aquakin.plant.disinfection import ChlorineContactUnit, UVUnit
from aquakin.plant.influent import charge_only_species
from aquakin.plant.storage import StorageTank
from aquakin.schema.loader import shipped_model_names

FEED = {"SS": 60.0, "XS": 100.0, "XB_H": 30.0, "SNH": 30.0, "SALK": 7.0}
SWING = "100 + 150*sin(2*pi*t)"


def _tank(model, feed, clock="d", **conditions):
    plant = Plant("p", time_unit=clock)
    plant.add_unit(CSTRUnit("tank", model, 1000.0, ["in"], conditions=conditions or {"T": 288.15}))
    plant.add_influent("feed", feed, to="tank.in")
    return plant


@pytest.mark.parametrize(("given", "message"), [
    ({"filtered_cod": 500.0}, "filtered_cod 500 is above total_cod 400"),
    ({"filtered_cod": 160.0, "flocculated_filtered_cod": 170.0}, "170 is above filtered_cod 160"),
])
def test_a_filtered_cod_above_what_it_was_filtered_from_is_refused(asm1, given, message):
    with pytest.raises(ValueError, match=message):
        characterize_influent(asm1, flow=1000.0, total_cod=400.0, tkn=40.0, **given)


@pytest.mark.parametrize(("total", "filtered"), [(400.0, 40.0), (500.0, 100.0), (np.full(2, 500.0), np.array([100.0, 200.0]))])
def test_a_default_is_never_above_the_measurement_it_is_part_of(total, filtered):
    """The flocculated COD, when not measured, is a fraction of the total, which a
    mostly particulate wastewater's filtered COD can be below: it is then the
    filtered COD, and a warning says so."""
    with pytest.warns(UserWarning, match=r"flocculated_filtered_cod was not given.*0\.202 of total_cod") as caught:
        states = fractionate(total_cod=total, filtered_cod=filtered, tkn=45.0, ammonia=30.0)
    assert len(caught) == 1 and caught[0].filename == __file__
    dissolved = states["SI"] + states["SS"]
    np.testing.assert_allclose(dissolved, np.minimum(0.202 * np.asarray(total), filtered), rtol=1e-6)
    np.testing.assert_allclose(
        sum(states[s] for s in ("SI", "SS", "XI", "XS", "XB_H", "XP")), total, rtol=1e-6)


def test_two_measurements_that_differ_by_rounding_are_one(asm1):
    given = dict(flow=1000.0, total_cod=400.0, tkn=45.0)
    near = characterize_influent(asm1, filtered_cod=80.8, flocculated_filtered_cod=81.4, **given)
    same = characterize_influent(asm1, filtered_cod=80.8, flocculated_filtered_cod=80.8, **given)
    np.testing.assert_array_equal(near.C, same.C)
    with pytest.raises(ValueError, match=r"83 is above filtered_cod 80\.8"):
        characterize_influent(asm1, filtered_cod=80.8, flocculated_filtered_cod=83.0, **given)


def test_a_mostly_particulate_influent_is_taken_with_its_measurements(asm1):
    feed = characterize_influent(asm1, flow=1000.0, total_cod=400.0, tkn=40.0, filtered_cod=40.0,
                                 flocculated_filtered_cod=30.0)
    i = asm1.species_index
    assert float(feed.C[0, i["SI"]] + feed.C[0, i["SS"]]) == pytest.approx(30.0)


def _with_condition(folder, name, units):
    """The two-species decay model with its one condition called ``name``."""
    with open("tests/fixtures/simple_model.yaml") as f:
        text = re.sub(r"name: T\b", f"name: {name}", f.read()).replace("units: K", f"units: {units}")
    path = folder / f"{name}.yaml"
    path.write_text(text)
    return aquakin.load_model_from_file(path)


@pytest.fixture(scope="module")
def renamed(tmp_path_factory):
    """The model with its temperature called ``Temp``."""
    return _with_condition(tmp_path_factory.mktemp("m"), "Temp", "K")


def test_a_temperature_the_model_would_not_read_is_refused(renamed):
    warm = renamed.influent({"A": 1.0}, Q=10.0, T=283.15)
    with pytest.raises(ValueError, match=r"'tank' would ignore the temperature of influent 'feed'.*'Temp'"):
        _tank(renamed, warm, "s", Temp=293.15).solve((0.0, 1.0))
    plant = _tank(renamed, renamed.influent({"A": 1.0}, Q=10.0), "s", Temp=293.15)
    with pytest.raises(ValueError, match=r"'tank' would ignore set_temperature\(10\)"):
        plant.set_temperature(10.0)
    plant.solve((0.0, 1.0))  # a plant that is given no temperature runs at the unit's own


def test_a_model_that_reads_no_temperature_takes_a_feed_that_has_one(tmp_path):
    """It ignores the temperature because nothing in it depends on one."""
    model = _with_condition(tmp_path, "light", "W/m2")

    def end(**T):
        feed = model.influent({"A": 1.0}, Q=10.0, **T)
        return np.asarray(_tank(model, feed, "s", light=100.0).solve((0.0, 1.0)).state[-1])

    np.testing.assert_array_equal(end(T=283.15), end())


@pytest.mark.parametrize("value", [-60.0, float("nan"), float("inf")])
def test_an_impossible_concentration_is_refused_by_name(asm1, value):
    with pytest.raises(ValueError, match="the concentration of SS must be finite and non-negative") as error:
        asm1.influent({**FEED, "SS": value}, Q=1000.0)
    assert ("clip it first" in str(error.value)) == np.isfinite(value)


def test_what_a_solve_leaves_below_zero_feeds_another_plant(asm1):
    C = np.tile(np.asarray(asm1.concentrations(FEED, base="zero")), (2, 1))
    C[1, asm1.species_index["SO"]] = -1e-9
    InfluentSeries(t=jnp.array([0.0, 1.0]), Q=jnp.ones(2), C=jnp.asarray(C), model=asm1)


def test_an_outlet_that_dips_below_zero_feeds_another_plant_and_a_deep_dip_says_what_to_do(asm1):
    """A solve to the default tolerance leaves an ammonia of -0.043 in a stream that
    peaks at 30. -1.56 is a wrong result of a model, and is refused."""
    j = asm1.species_index["SNH"]
    C = np.tile(np.asarray(asm1.concentrations(FEED, base="zero")), (3, 1))
    C[1, j] = -0.043
    InfluentSeries(t=jnp.arange(3.0), Q=jnp.ones(3), C=jnp.asarray(C), model=asm1)
    C[1, j] = -1.56
    with pytest.raises(ValueError, match=r"SNH.*-1\.56.*by difference.*earlier solve.*clip"):
        InfluentSeries(t=jnp.arange(3.0), Q=jnp.ones(3), C=jnp.asarray(C), model=asm1)


@pytest.mark.parametrize("name", shipped_model_names())
def test_a_sign_mistake_is_refused_whatever_the_size_of_the_species(name):
    """In every shipped model, for every species: a twentieth of its reference value
    below zero, or for one whose reference is 0 a twentieth of the model's median.
    These run from 1e-7 mol/L to thousands of g/m3."""
    model = aquakin.load_model(name)
    usual = np.abs(np.asarray(model.default_concentrations()))
    charges = charge_only_species(model)
    for species, value in zip(model.species, usual, strict=True):
        if species in charges:  # an acid stream's alkalinity
            model.influent({species: -0.05 * (value or 1.0)}, Q=1.0)
            continue
        wrong = -0.05 * (value or np.median(usual[usual > 0]))
        with pytest.raises(ValueError, match=f"the concentration of {re.escape(species)} must be"):
            model.influent({species: wrong}, Q=1.0)


@pytest.mark.parametrize(("Q", "composition", "what"), [
    (SWING, FEED, r"flow Q falls below zero, to -50 at t = 0.75"),
    ("100", {**FEED, "SNH": "10 + 20*sin(2*pi*t)"}, "concentration of SNH falls below zero, to -10"),
])
def test_a_pattern_below_zero_is_refused_before_a_solve_and_by_the_check(asm1, Q, composition, what):
    plant = _tank(asm1, InfluentExpression(asm1, Q=Q, composition=composition))
    with pytest.raises(ValueError, match=f"influent 'feed': its {what}"):
        plant.solve((0.0, 2.0))
    assert re.search(what, plant.check().inlet_flow_errors[0])
    params = plant.default_parameters()
    with pytest.raises(ValueError, match=what):
        jax.eval_shape(lambda s: plant.solve((0.0, 2.0), params=params).state * s, 1.0)


def test_an_acid_feed_has_a_negative_alkalinity(asm1):
    """As numbers and as a pattern: alkalinity is a balance of charge, not a material."""
    held = {n: charge_only_species(aquakin.load_model(n)) for n in shipped_model_names()}
    assert held["asm1"] == held["asm2d_chemp"] == held["asmn_n2o"] == {"SALK"}  # not its dosed iron
    assert held["asm2d_tud"] == {"SHCO"} and held["adm1"] == {"S_cat", "S_an"}
    assert held["ozone_bromate"] == held["precipitation_metal_phosphate"] == set()
    asm1.influent({**FEED, "SALK": -0.5}, Q=100.0)
    plant = _tank(asm1, InfluentExpression(asm1, Q="100", composition={**FEED, "SALK": "-0.5 + 0.1*sin(t)"}))
    assert plant.check().inlet_flow_errors == []
    plant.solve((0.0, 0.01))


def test_a_pattern_cut_off_at_zero_runs(asm1):
    plant = _tank(asm1, InfluentExpression(asm1, Q=f"max(0, {SWING})", composition=FEED))
    assert plant.check().inlet_flow_errors == []
    plant.solve((0.0, 0.1))


def test_a_gradient_in_a_patterns_constant_runs_unchecked(simple_model):
    """A traced constant has no value to check. The tank starts empty and its
    decay is linear, so what it holds is proportional to the feed's strength and
    the gradient is the content over that strength."""
    feed = InfluentExpression(simple_model, Q="100", composition={"A": "strength*(1 + 0.5*sin(t))"},
                              constants={"strength": 2.0})
    plant = _tank(simple_model, feed, "s", T=293.15)
    i, y0 = plant.parameter_index("feed.strength"), jnp.zeros(plant.initial_state().shape)

    def held(strength):
        params = plant.default_parameters().at[i].set(strength)
        return plant.solve((0.0, 5.0), params=params, y0=y0).state[-1, 0]

    value, slope = jax.value_and_grad(held)(2.0)
    assert float(value) > 0.1
    assert float(slope) == pytest.approx(float(value) / 2.0, rel=1e-4)


def test_a_balance_of_a_name_no_model_has_is_refused(asm1):
    plant = _tank(asm1, asm1.influent(FEED, Q=1000.0))
    solution = plant.solve((0.0, 0.1), t_eval=jnp.linspace(0.0, 0.1, 3))
    with pytest.raises(ValueError, match=r"no model of the plant has a component 'TN'; choose from \['COD', 'N', 'P'\]"):
        plant.mass_balance(solution, components=["TN"])
    assert set(plant.mass_balance(solution).components) == {"COD", "N", "P"}  # P: asm1 has none


@pytest.mark.parametrize(("build", "message"), [
    (lambda m: AerationSystem(depth=4.5, blower_efficiency=60.0), r"blower_efficiency.*for 60 %, give 0.6"),
    (lambda m: StorageTank("s", m, 100.0, initial_fraction=50.0), r"initial_fraction.*for 50 %, give 0.5"),
    (lambda m: ChlorineContactUnit("c", m, 10.0, 5.0, ct_per_log=1.0, baffling_factor=70.0), "baffling_factor"),
    (lambda m: UVUnit("u", m, 10.0, 5.0, d10=20.0, baffling_factor=70.0), "baffling_factor"),
    (lambda m: Aeration(kla=100.0, alpha=60.0), "alpha is a fraction, at most 2"),
    (lambda m: Aeration(kla=100.0, beta=95.0), "beta is a fraction, at most 2"),
    (lambda m: Aeration(kla=100.0, ref_T=20.0), r"ref_T is in kelvin, but 20.0 reads as Celsius"),
    (lambda m: UVUnit("u", m, 10.0, 5.0, d10=20.0, uvt=50.0), "uvt without uvt_ref corrects nothing"),
    (lambda m: UVUnit("u", m, 10.0, 5.0, d10=20.0, uvt_ref=70.0), "uvt_ref without uvt corrects nothing"),
])
def test_a_percentage_a_celsius_or_half_a_correction_is_refused(asm1, build, message):
    with pytest.raises(ValueError, match=message):
        build(asm1)


def test_an_unusual_transfer_factor_is_taken():
    assert Aeration(kla=100.0, alpha=1.2, beta=1.05).alpha == 1.2
