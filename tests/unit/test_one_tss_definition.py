"""One TSS definition: the clarifiers', the sludge metrics' and the measured channel's.

The secondary clarifier weighs each settling particulate by its TSS factor
(``bsm1._settler_tss_factors`` over ``solids_species``): ``lumped_tss_weights``
for a model with a TSS state, otherwise the ASM1 factor 0.75 on each
particulate carrying COD. ``design.tss_of`` (the sludge metrics),
``metrics.derived_TSS`` (the effluent metrics) and the measured ``TSS`` channel
must read the same solids on every model, not only ASM1 (#1423, step 7).
"""

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant._constants import tss_unit
from aquakin.plant.bsm.bsm1 import _bsm1_solids, _settler_tss_factors
from aquakin.plant.design import tss_of
from aquakin.plant.measures import channel_unit, measure_map
from aquakin.plant.metrics import derived_TSS

#: Activated-sludge, digestion and sewer models without a TSS state: the
#: clarifier counts every particulate carrying COD at 0.75.
NON_LUMPED = ("asm1", "asm1_ammonia_limitation", "asmn_n2o", "adm1", "wats_sewer")


def _clarifier_tss(model, C) -> np.ndarray:
    """TSS as the BSM1 builder's clarifier weighs it (the settler's own factors)."""
    settling, tss = _bsm1_solids(model, None, None)
    factors = _settler_tss_factors(model, settling, tss, derived=True)
    C = np.asarray(C)
    return sum(f * C[..., model.species_index[s]] for s, f in factors.items())


def _composition(model, seed=0) -> np.ndarray:
    return np.random.default_rng(seed).uniform(1.0, 100.0, (3, model.n_species))


@pytest.mark.parametrize("name", NON_LUMPED)
def test_sludge_effluent_and_measured_tss_are_the_clarifier_s(name):
    """On a model without ASM1 names, ``tss_of`` used to read only the ASM1
    names present (or fail on none), so the sludge metrics and the clarifier
    counted different solids."""
    model = aquakin.load_model(name)
    C = _composition(model)
    expected = _clarifier_tss(model, C)
    np.testing.assert_allclose(np.asarray(tss_of(model)(jnp.asarray(C))), expected, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(derived_TSS(jnp.asarray(C), model)), expected, rtol=1e-13)
    measured = C @ measure_map(model, ("TSS",)).W[:, 0]
    np.testing.assert_allclose(measured, expected, rtol=1e-13)


def test_plantwide_core_tss_counts_every_cod_particulate(plantwide_core):
    """The issue's case: ``tss_of`` counted XS and XI alone (112.5 against the
    clarifier's 136.0); every particulate carrying COD counts at 0.75."""
    model = plantwide_core
    C = _composition(model, seed=1)[0]
    by_hand = 0.75 * sum(
        C[model.species_index[s]] for s in ("XI", "XS", "XH", "XAUT", "XPRO", "XAC", "XH2M")
    )
    assert float(tss_of(model)(C)) == pytest.approx(by_hand, rel=1e-13)
    assert float(derived_TSS(C, model)) == pytest.approx(by_hand, rel=1e-13)
    assert float(C @ measure_map(model, ("TSS",)).W[:, 0]) == pytest.approx(by_hand, rel=1e-13)
    assert float(_clarifier_tss(model, C)) == pytest.approx(by_hand, rel=1e-13)


def test_asm1_tss_is_the_copp_expression_bit_for_bit(asm1):
    """ASM1 keeps the benchmark's evaluation order, so BSM1 / BSM2 do not move."""
    C = jnp.asarray(_composition(asm1, seed=2))
    i = asm1.species_index
    copp = 0.75 * (C[:, i["XS"]] + C[:, i["XI"]] + C[:, i["XB_H"]] + C[:, i["XB_A"]] + C[:, i["XP"]])
    np.testing.assert_array_equal(np.asarray(derived_TSS(C, asm1)), np.asarray(copp))
    np.testing.assert_array_equal(np.asarray(tss_of(asm1)(C)), np.asarray(copp))


def test_a_model_whose_particulates_carry_no_cod_has_no_tss():
    """Metal precipitates (moles) settle but carry no COD, so the model has no
    TSS species: the metrics say so instead of returning 0 or failing on an
    empty float index."""
    model = aquakin.load_model("precipitation_metal_phosphate")
    message = "model 'precipitation_metal_phosphate' has no TSS species: no particulate of it carries COD"
    with pytest.raises(ValueError, match=message):
        tss_of(model)
    with pytest.raises(ValueError, match=message):
        derived_TSS(jnp.ones((2, model.n_species)), model)
    with pytest.raises(KeyError, match=message + r"; give its TSS as Measure\('TSS'"):
        measure_map(model, ("TSS",))


def test_a_model_without_particulates_has_no_tss(simple_model):
    with pytest.raises(ValueError, match="has no TSS species: no particulate of it carries COD"):
        derived_TSS(jnp.ones(simple_model.n_species), simple_model)


def test_a_lumped_tss_state_is_the_measured_tss(asm2d):
    """On a model with a TSS state the channel reads the state, which its
    reactions keep equal to the particulates the clarifier weighs."""
    W = measure_map(asm2d, ("TSS",)).W[:, 0]
    np.testing.assert_array_equal(W, np.eye(asm2d.n_species)[asm2d.species_index["XTSS"]])


@pytest.mark.parametrize(
    ("name", "unit"),
    [("asm1", "g/m3"), ("wats_sewer", "g/m3"), ("adm1", "kg/m3"), ("asm2d", "g_TSS/m³")],
)
def test_the_tss_channel_is_in_the_unit_of_the_model_s_solids(name, unit):
    """ADM1's particulates are kg COD/m³, so its TSS is kg/m³, not the ASM1 g/m³."""
    assert channel_unit(aquakin.load_model(name), "TSS", "d") == unit


def test_tss_species_in_unreadable_or_mixed_units_are_taken_as_grams_per_m3(adm1):
    units = dict(adm1.species_units)
    mixed = dataclasses.replace(adm1, species_units=units | {"X_I": "gCOD/m³"})
    assert tss_unit(mixed) == "g/m3"
    unreadable = dataclasses.replace(
        adm1, species_units={s: ("not a unit" if s.startswith("X_") else u) for s, u in units.items()}
    )
    assert tss_unit(unreadable) == "g/m3"
