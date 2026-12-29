"""A dissolved species typed 1000 times too high warns (#1887).

ASM1 declares its alkalinity in mol/m3, ASM2d and ASM3 in kmol/m3, so ASM1's
usual 7 typed into the others is 7 mol/L and switches the alkalinity limit off.
The rule reads the declared unit and phase: a dissolved species above 1 mol/L.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.core.plausibility import (
    IMPLAUSIBLE_MOL_PER_L,
    REFERENCE_FACTOR,
    ImplausibleConcentrationWarning,
    implausible_concentrations,
    plausible_limit,
)
from aquakin.plant import CSTRUnit, InfluentExpression, InfluentSeries, Plant
from aquakin.plant.dosing import Reagent
from aquakin.plant.influent import influent_peaks
from aquakin.plant.spec import check_spec
from aquakin.schema.loader import shipped_model_names


def _caught(action):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        action()
    return [w for w in caught if w.category is ImplausibleConcentrationWarning]


def _tank(model):
    plant = Plant("works", time_unit="d")
    plant.add_unit(CSTRUnit("tank", model, volume=1000.0, input_port_names=["in"],
                            conditions={"T": 293.15}))
    return plant


@pytest.mark.parametrize("name", shipped_model_names())
def test_no_shipped_default_is_implausible(name):
    model = aquakin.load_model(name)
    values = dict(zip(model.species, model.default_concentrations(), strict=True))
    assert implausible_concentrations(model, values) == []


def test_asm1s_alkalinity_typed_into_asm3_warns_with_both_units():
    asm3 = aquakin.load_model("asm3")
    (found,) = _caught(lambda: asm3.concentrations({"SALK": 7.0, "SNH4": 25.0}))
    message = str(found.message)
    for part in ("asm3", "SALK = 7 kmol/m³", "7000 mol/m³"):
        assert part in message
    assert "SNH4" not in message
    assert found.filename == __file__


def test_the_same_number_in_mol_per_m3_is_silent():
    asm1 = aquakin.load_model("asm1")
    assert _caught(lambda: asm1.concentrations({"SALK": 7.0})) == []


@pytest.mark.parametrize("name", shipped_model_names())
def test_every_shipped_model_has_the_one_limit(name):
    """Their reference concentrations are far below 1 mol/L, so none is on a
    scale of its own: adm1, the strongest, holds 0.095."""
    assert plausible_limit(aquakin.load_model(name)) == IMPLAUSIBLE_MOL_PER_L


def test_a_model_on_a_larger_scale_is_judged_on_its_own(simple_model):
    """simple_decay starts A at 1 mol/L, so 2 is ordinary and 11 is not."""
    assert plausible_limit(simple_model) == REFERENCE_FACTOR
    assert implausible_concentrations(simple_model, {"A": 2.0, "B": 10.0}) == []
    assert len(implausible_concentrations(simple_model, {"A": 11.0})) == 1


def test_the_limit_itself_is_silent():
    asm3 = aquakin.load_model("asm3")
    assert implausible_concentrations(asm3, {"SALK": IMPLAUSIBLE_MOL_PER_L}) == []
    assert implausible_concentrations(asm3, {"SALK": 1.001 * IMPLAUSIBLE_MOL_PER_L}) != []


@pytest.mark.parametrize("feed", ["constant", "record", "expression"])
def test_a_feed_warns_once_where_it_joins_the_plant(feed):
    """Whatever way it was built, and the record at its largest sample."""
    asm3 = aquakin.load_model("asm3")
    if feed == "constant":
        build = lambda: asm3.influent({"SALK": 7.0}, Q=1000.0)
    elif feed == "record":
        low = asm3.concentrations({"SALK": 0.007}, base="zero")
        C = jnp.stack([low, low * 1000.0])
        build = lambda: InfluentSeries(t=jnp.array([0.0, 1.0]), Q=jnp.full(2, 1000.0), C=C, model=asm3)
    else:
        build = lambda: InfluentExpression(asm3, Q="1000", composition={"SALK": "7"})
    plant = _tank(asm3)
    (found,) = _caught(lambda: plant.add_influent("feed", build(), to="tank.in"))
    assert "influent 'feed'" in str(found.message) and "7000 mol/m³" in str(found.message)
    assert found.filename == __file__


def test_a_feed_declared_in_the_other_unit_is_converted_and_silent():
    asm3 = aquakin.load_model("asm3")
    feed = asm3.influent({"SALK": 7.0}, Q=1000.0, units={"SALK": "mol/m3"})
    assert _caught(lambda: _tank(asm3).add_influent("feed", feed, to="tank.in")) == []


def test_a_strong_reagent_is_silent():
    asm3 = aquakin.load_model("asm3")
    assert _caught(lambda: Reagent.from_species(asm3, SALK=10.0, label="soda")) == []


def test_a_gradient_through_the_builder_is_not_disturbed():
    asm3 = aquakin.load_model("asm3")
    i = asm3.species_index["SALK"]
    grad = jax.grad(lambda x: asm3.concentrations({"SALK": x})[i] ** 2)(7.0)
    assert float(grad) == pytest.approx(14.0)


def test_the_check_lists_a_feed_for_the_editor_and_an_assistant():
    """A flowsheet opened from a file warns nobody in the editor; its check does."""
    asm3 = aquakin.load_model("asm3")
    plant = _tank(asm3)
    with pytest.warns(ImplausibleConcentrationWarning):
        plant.add_influent("feed", asm3.influent({"SALK": 7.0}, Q=1000.0), to="tank.in")
    result = plant.check()
    (message,) = result.warnings
    assert result.ok and "influent 'feed'" in message
    with pytest.warns(ImplausibleConcentrationWarning):  # reading the file adds the feed
        assert message in check_spec(plant.to_spec())["warnings"]


def test_a_gradient_through_a_feed_is_not_disturbed():
    """A feed whose concentration is differentiated holds no number to judge, so
    adding it neither fails nor warns, and the derivative is the feed's own."""
    asm3 = aquakin.load_model("asm3")
    i = asm3.species_index["SALK"]

    def fed(alkalinity):
        plant = _tank(asm3)
        plant.add_influent("feed", asm3.influent({"SALK": alkalinity}, Q=1000.0), to="tank.in")
        return 3.0 * plant.influents["feed"].at(jnp.asarray(0.0)).C[i]

    grad = []
    said = _caught(lambda: grad.append(jax.grad(fed)(7.0)))
    assert said == [] and float(grad[0]) == pytest.approx(3.0)


@pytest.mark.parametrize("patterned", [False, True])
def test_a_concrete_feed_is_judged_inside_a_callers_trace(patterned):
    """A plant built and checked in a function under ``jax.jit`` warns as one
    outside it, for a feed given as numbers or as expressions."""
    asm3 = aquakin.load_model("asm3")
    feed = {"SALK": 7.0, "SS": 60.0}
    found = []

    def built(scale):
        plant = _tank(asm3)
        series = InfluentExpression(asm3, "1000", feed) if patterned else InfluentSeries(
            t=np.arange(2.0), Q=np.ones(2), model=asm3,
            C=np.tile([feed.get(s, 0.0) for s in asm3.species], (2, 1)))
        plant.add_influent("feed", series, to="tank.in")
        found.extend(m for m in plant.check().warnings if "SALK = 7 kmol/m³" in m)
        return scale

    caught = _caught(lambda: jax.jit(built)(1.0))
    assert len(found) == 1
    assert any("influent 'feed'" in str(w.message) for w in caught)


def test_a_peak_beside_a_step_is_seen():
    """A record gives one time twice to write a step; the peak may stand on either side."""
    model = aquakin.load_model("asm1")
    j = model.species_index["SS"]
    for SS in ([1.0, 5000.0, 2.0, 1.0], [1.0, 2.0, 5000.0, 1.0]):
        C = np.zeros((4, model.n_species))
        C[:, j] = SS
        record = InfluentSeries(t=jnp.array([0.0, 1.0, 1.0, 2.0]), Q=jnp.ones(4), C=jnp.asarray(C), model=model)
        assert influent_peaks(record)["SS"] == 5000.0
