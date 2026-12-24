"""``uv_h2o2`` computes Liao & Gurol (1995)'s radical and carbonate reactions:
every process rate and dC/dt of ``tests/published/uv_h2o2.py``, transcribed
from the paper before reading the model file (#1739).

PARTIAL: the photolysis and target reactions follow Glaze et al. (1987) in the
model file's references, which is not held; their form is compared with Liao &
Gurol's. The lumped background scavenging is the model's own.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from tests.published import uv_h2o2 as published
from tests.published_rhs import RTOL

MODEL = "uv_h2o2"

#: What the model does differently, each reproduced by an option or a value.
DIFFERENCES = {
    "peroxide is the total": "the model's H2O2 is [H2O2] + [HO2-], split by its pKa",
    "reaction 4": "two radicals at k4 [HO2]^2, as Audenaert et al. (2011) write it, where Eq. "
    "23 removes half as many. Reaction 5 carries the dismutation above pH 5",
    "carbonate splits": "HCO3- is C_T times the product of two acid-base splits, within "
    "2e-4 of the balance's",
    "reaction 3 left out": "HO2 + H2O2, 'no significant contribution' by the paper (p. 3008)",
    "generic target": "k_M is 5e9 for an unnamed target, where Table 1's 3e9 is n-BuCl's",
    "photolysis constant": "k1 is k_photo times the fluence rate, for Eq. 22's optics",
}
OPTIONS = {"peroxide_total": True, "two_radicals_at_k4": True,
           "independent_carbonate_splits": True}

SPECIES = {"H2O2": "H2O2", "OH": "OH", "M": "target", "HO2_T": "HO2", "CO3_rad": "CO3rad"}

#: Paper process -> the model reactions it is the sum of, each with the
#: radicals of ``HO2_T`` (reactions 4 and 5) or 1 per unit of its rate.
PROCESSES = {
    "photolysis": {"H2O2_photolysis": 1}, "OH_H2O2": {"OH_H2O2": 1}, "HO2_H2O2": {},
    "disproportionation": {"HO2_dismutation": 2, "HO2_O2_dismutation": 2},
    "OH_carbonate": {"OH_HCO3": 1, "OH_CO3": 1}, "CO3_H2O2": {"CO3_H2O2": 1},
    "CO3_O2": {"CO3_O2": 1}, "OH_M": {"OH_target": 1},
}

PARAMETERS = {
    "k2_H2O2": "OH_H2O2.k_OH_H2O2", "k2_HO2": "OH_H2O2.k_OH_HO2m",
    "k4": "HO2_dismutation.k_HO2_HO2", "k5": "HO2_O2_dismutation.k_HO2_O2",
    "k7_HCO3": "OH_HCO3.k_OH_HCO3", "k7_CO3": "OH_CO3.k_OH_CO3",
    "k9_H2O2": "CO3_H2O2.k_CO3_H2O2", "k9_HO2": "CO3_H2O2.k_CO3_HO2m",
    "k10": "CO3_O2.k_CO3_O2", "kM": "OH_target.k_OH_target",
}
PKA = {"H2O2": "pKa_H2O2", "HO2": "pKa_HO2", "H2CO3": "pKa_H2CO3", "HCO3": "pKa_HCO3"}

C = {"H2O2": 3e-4, "OH": 2e-12, "M": 1e-6, "HO2_T": 4e-8, "CO3_rad": 5e-10}
C_T = 4e-3
FLUENCE = 0.7


def _model_terms(model, params, pH, scavenging=0.0):
    state = {**dict.fromkeys(model.species, 0.0), "C_T": C_T,
             **{SPECIES[s]: v for s, v in C.items()}}
    conditions = {"pH": jnp.asarray([pH]), "fluence_rate": jnp.asarray([FLUENCE]),
                  "OH_scavenging": jnp.asarray([scavenging])}
    c = model.concentrations(state)
    rates = np.asarray(model.rates(c, jnp.asarray(params), conditions, 0))
    dcdt = np.asarray(model.dCdt(c, jnp.asarray(params), conditions, 0))
    return (dict(zip(model.reaction_names, rates, strict=True)),
            dict(zip(model.species, dcdt, strict=True)))


def _check(model, pH, scaled):
    """The model against the paper with its constants (and, ``scaled``, each
    multiplied by a different factor)."""
    params = np.asarray(model.default_parameters()).copy()
    constants = {**published.CONSTANTS, "k3": 0.0, "kM": 5.0e9}
    for n, (name, parameter) in enumerate(sorted(PARAMETERS.items())):
        if scaled:
            constants[name] *= 1.0 + 0.05 * (n + 1)
            params[model.param_index[parameter]] *= 1.0 + 0.05 * (n + 1)
    k1 = 1.0e-3 * FLUENCE
    want = published.rates(C, pH, C_T, k1, constants, **OPTIONS)
    got, dcdt = _model_terms(model, params, pH)
    for process, reactions in PROCESSES.items():
        total = sum(factor * got[r] for r, factor in reactions.items())
        assert total == pytest.approx(want[process], rel=10 * RTOL), process
    expected = published.dcdt(want)
    for species, value in zip(published.SPECIES, expected, strict=True):
        scale = max(abs(published.STOICHIOMETRY[p].get(species, 0.0) * want[p])
                    for p in published.PROCESSES)
        assert dcdt[SPECIES[species]] == pytest.approx(value, rel=10 * RTOL, abs=RTOL * scale)
    assert dcdt["products"] == pytest.approx(want["OH_M"])


@pytest.mark.verifies(
    "uv_h2o2",
    source="Liao & Gurol 1995 and Buxton et al. 1988",
    against="published_equations",
    scope="partial: the photolysis and target reactions, compared in form only, and the lumped background scavenging",
)
@pytest.mark.parametrize("scaled", [False, True], ids=["defaults", "scaled"])
@pytest.mark.parametrize("pH", [4.0, 5.5, 7.6, 8.2, 10.5, 11.8])
def test_uv_h2o2_computes_liao_and_gurols_reactions(pH, scaled):
    _check(aquakin.load_model(MODEL), pH, scaled)


def test_every_reaction_is_compared_or_named():
    model = aquakin.load_model(MODEL)
    compared = {r for reactions in PROCESSES.values() for r in reactions}
    assert set(model.reaction_names) - compared == {"OH_scavenging"}


def test_the_background_takes_hydroxyl_first_order():
    model = aquakin.load_model(MODEL)
    params = model.default_parameters()
    _, without = _model_terms(model, params, 7.6)
    _, with_background = _model_terms(model, params, 7.6, scavenging=5e4)
    lost = {s: without[s] - with_background[s] for s in model.species}
    assert lost.pop("OH") == pytest.approx(5e4 * C["OH"], rel=1e-9)
    assert not any(lost.values())


def test_the_constants_are_table_1s():
    model = aquakin.load_model(MODEL)
    params = np.asarray(model.default_parameters())
    for name, parameter in PARAMETERS.items():
        if name != "kM":
            assert params[model.param_index[parameter]] == published.CONSTANTS[name], name
    for acid, parameter in PKA.items():
        assert params[model.param_index[parameter]] == published.PKA[acid], acid


def test_the_hydroxyl_constants_are_buxtons():
    for name, value in published.BUXTON.items():
        assert published.CONSTANTS[name] == value, name


def test_the_choices_are_small_where_the_process_runs():
    """At pH 6 to 9 the model's choices move no process by more than 0.1 %
    from the paper's own reading, and leaving out reaction 3 changes the
    superoxide's loss by less than 0.1 %."""
    for pH in (6.0, 7.5, 9.0):
        paper = published.rates(C, pH, C_T, 1e-3, peroxide_total=True)
        ours = published.rates(C, pH, C_T, 1e-3, **OPTIONS)
        for process, value in paper.items():
            assert ours[process] == pytest.approx(value, rel=1e-3), (pH, process)
        assert paper["HO2_H2O2"] < 1e-3 * paper["disproportionation"]


#: Errors planted in the model file.
PLANTED = {
    "superoxide pKa for the peroxide's": (
        "(k_CO3_H2O2 * pH_switch(pKa_H2O2)", "(k_CO3_H2O2 * pH_switch(pKa_HO2)"),
    "one hydroxyl per photon": ("OH: +2", "OH: +1"),
    "carbonate radical on all of the superoxide pool": (
        "k_CO3_O2 * [CO3rad] * [HO2] * (1 - pH_switch(pKa_HO2))", "k_CO3_O2 * [CO3rad] * [HO2]"),
    "bicarbonate's constant mistyped": ("value: 8.5e6", "value: 5.8e6"),
}


@pytest.mark.parametrize("plant", sorted(PLANTED))
def test_the_comparison_fails_on_a_planted_error(tmp_path, plant):
    old, new = PLANTED[plant]
    text = (Path(aquakin.__file__).parent / "models" / f"{MODEL}.yaml").read_text()
    assert text.count(old) == 1
    path = tmp_path / f"{MODEL}.yaml"
    path.write_text(text.replace(old, new))
    model = aquakin.load_model_from_file(path)
    failures = 0
    for pH in (4.0, 7.6):
        try:
            _check(model, pH, scaled=False)
        except AssertionError:
            failures += 1
    assert failures > 0, f"the planted {plant} passed the comparison"
