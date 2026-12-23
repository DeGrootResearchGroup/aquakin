"""One TSS definition: the clarifiers', the sludge metrics' and the measured channel's.

The secondary clarifier weighs each settling particulate by its TSS factor
(``bsm1._settler_tss_factors`` over ``solids_species``): ``lumped_tss_weights``
for a model with a TSS state, otherwise the ASM1 factor 0.75 on each
particulate carrying COD. ``design.tss_of`` (the sludge metrics),
``metrics.derived_TSS`` (the effluent metrics) and the measured ``TSS`` channel
must read the same solids on every model, not only ASM1 (#1423, step 7).
"""

import dataclasses
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant._constants import tss_unit
from aquakin.plant.bsm.bsm1 import _bsm1_solids, _settler_tss_factors
from aquakin.plant.design import tss_of
from aquakin.plant.measures import channel_unit, measure_map
from aquakin.plant.metrics import derived_TSS
from aquakin.schema.loader import shipped_model_data, shipped_model_names
from tests.helpers import write_yaml
from tests.model_variants import compiled, renamed_species, with_renamed_species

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


@pytest.fixture(scope="module", params=["asm3", "asm2d"])
def renamed_tss(request):
    """``(shipped model, the model with every species renamed, the new names)``."""
    data = shipped_model_data(request.param)
    renamed = compiled(with_renamed_species(data))
    return aquakin.load_model(request.param), renamed, renamed_species(data)


def test_a_renamed_lumped_tss_state_is_still_the_model_s_tss(renamed_tss):
    """The TSS state is the species declared ``lumped_tss``, whatever its name
    (#1613: a name list made a renamed ASM3 ``XSS`` fall back to 0.75 on every
    particulate, XH from 0.9 and XSTO from 0.6)."""
    from aquakin.plant._constants import lumped_tss_state, tss_weights

    shipped, renamed, names = renamed_tss
    state = names[lumped_tss_state(shipped)]
    assert lumped_tss_state(renamed) == state
    want = {names[s]: w for s, w in tss_weights(shipped).items()}
    assert tss_weights(renamed) == want
    assert want[state] == 0.0 and len(set(want.values())) > 2
    W = measure_map(renamed, ("TSS",)).W[:, 0]
    np.testing.assert_array_equal(W, np.eye(renamed.n_species)[renamed.species_index[state]])


_TSS_TOY = """
model: {{name: toy_tss, version: "1.0"}}
species:
  - {{name: XB, units: g_COD/m3, phase: particulate}}
  - {{name: solids, units: g_TSS/m3, phase: {phase}{flag}}}
  - {{name: other, units: g_TSS/m3, phase: particulate{other_flag}}}
parameters:
  k: {{value: 1.0}}
reactions:
  - name: growth
    rate: "k * [XB]"
    stoichiometry: {{XB: 1, solids: 0.9}}
"""


@pytest.mark.parametrize(
    ("phase", "flag", "other_flag", "match"),
    [
        ("particulate", ", lumped_tss: true", ", lumped_tss: true", "all set lumped_tss"),
        ("soluble", ", lumped_tss: true", "", "sets lumped_tss but is in the soluble phase"),
    ],
)
def test_a_model_has_at_most_one_particulate_lumped_tss_state(
    tmp_path, phase, flag, other_flag, match
):
    body = _TSS_TOY.format(phase=phase, flag=flag, other_flag=other_flag)
    with pytest.raises(ValueError, match=match):
        aquakin.load_model_from_file(write_yaml(tmp_path, body))


def test_a_particulate_in_a_tss_unit_without_a_lumped_state_warns_until_one_is_declared(tmp_path):
    """The TSS unit only prompts the warning; following it declares the state,
    after which the model's TSS is that state, without a warning."""
    from aquakin.plant._constants import lumped_tss_state

    plain = _TSS_TOY.format(phase="particulate", flag="", other_flag="")
    with pytest.warns(UserWarning, match=r"\['solids', 'other'\] are particulates in a TSS unit"):
        unflagged = aquakin.load_model_from_file(write_yaml(tmp_path, plain))
    assert lumped_tss_state(unflagged) is None

    flagged = _TSS_TOY.format(phase="particulate", flag=", lumped_tss: true", other_flag="")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = aquakin.load_model_from_file(write_yaml(tmp_path, flagged))
    assert lumped_tss_state(model) == "solids"
    np.testing.assert_array_equal(
        measure_map(model, ("TSS",)).W[:, 0], np.eye(3)[model.species_index["solids"]]
    )


def _asm3_without_its_tss_flag(units):
    """ASM3 as a user's own file, its XSS state in ``units`` and not declared."""
    data = shipped_model_data("asm3")
    (xss,) = [s for s in data["species"] if s["name"] == "XSS"]
    del xss["lumped_tss"]
    xss["units"] = units
    return data, xss


@pytest.mark.parametrize("with_composition", [True, False])
@pytest.mark.parametrize("units", ["g/m3", "mg/L", "g_SS/m3", "g_VSS/m3", "g_TSS/m3"])
def test_an_undeclared_solids_state_is_reported_whatever_its_unit(units, with_composition):
    """#1800: XSS in ``g/m3`` was left out of the TSS with no warning. Declaring it, as
    the warning says, makes the model's TSS that state."""
    data, xss = _asm3_without_its_tss_flag(units)
    if not with_composition:
        for species in data["species"]:
            for key in ("composition", "excluded_from_lab_cod", "nitrogen_form"):
                species.pop(key, None)
    with pytest.warns(aquakin.ModelFileWarning, match=r"species \['XSS'\] are particulates"):
        compiled(data)

    xss["lumped_tss"] = True
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = compiled(data)
    np.testing.assert_array_equal(
        measure_map(model, ("TSS",)).W[:, 0], np.eye(model.n_species)[model.species_index["XSS"]]
    )


@pytest.mark.parametrize(("units", "warned"), [("mol/m3", True), ("g_P/m3", False)])
def test_a_model_extending_asm1_is_warned_of_a_solid_but_not_of_a_content(tmp_path, units, warned):
    """A precipitate added to ASM1 is solids its TSS estimate leaves out; phosphorus
    carried on the solids, like ASM1's own XND, is not a solid of its own."""
    path = write_yaml(
        tmp_path,
        f"""
model: {{name: asm1_added, extends: asm1}}
species:
  - {{name: X_added, units: {units}, phase: particulate, composition: {{P: 1.0}}}}
""",
    )
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        aquakin.load_model_from_file(path)
    messages = [str(w.message) for w in record]
    assert len(messages) == warned
    assert all("['X_added'] are particulates not measured as COD" in m for m in messages)


def test_a_model_with_no_particulate_cod_is_not_told_its_tss_is_estimated():
    """Its TSS is refused where it is read, so there is no estimate to report."""
    from aquakin.plant._constants import model_tss

    data = {
        "model": {"name": "one_solid"},
        "species": [{"name": "X", "units": "g/m3", "phase": "particulate"}],
        "parameters": {"k": {"value": 1.0}},
        "reactions": [{"name": "r", "rate": "k * [X]", "stoichiometry": {"X": -1}}],
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = compiled(data)
    with pytest.raises(ValueError, match="no particulate of it carries COD"):
        model_tss(np.ones(1), model)


@pytest.mark.parametrize("name", shipped_model_names())
def test_no_shipped_model_warns_of_an_undeclared_solids_state(name):
    """Each declares its TSS state or has only COD, nitrogen or no COD particulates."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", aquakin.ModelFileWarning)
        assert compiled(shipped_model_data(name)).name
