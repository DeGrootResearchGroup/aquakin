"""``positivity_limiter.thresholds``: a species' own limiter threshold.

The one ``threshold`` is a number in every species' own unit, so 1e-3 is a
thousandth of a gram per m3 for nitrate and a whole mole per m3 for an
alkalinity in kmol/m3, a level real waters reach. A species named in
``thresholds`` is throttled below its own value instead.
"""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.core.rational import rational_system
from aquakin.integrate.colored_jacobian import structural_sparsity_pattern
from aquakin.schema.loader import shipped_model_names
from aquakin.utils.units import conversion_factor
from tests.helpers import write_yaml

_T = {"T": jnp.asarray([293.15])}

_DECAY = """
model: {name: decays, version: "1.0", description: "Two first-order decays."}
species:
  - {name: A, units: kmol/m3, default_concentration: 5.0e-3}
  - {name: B, units: mol/m3, default_concentration: 1.0e-4}
  - {name: P, units: mol/m3, default_concentration: 0.0}
conditions:
  - {name: T, units: K, default: 293.15}
reactions:
  - name: A_to_P
    rate: "kA * [A]"
    parameters: {kA: {value: 2.0, units: "1/d"}}
    stoichiometry: {A: -1, P: 1000}
  - name: B_to_P
    rate: "kB * [B]"
    parameters: {kB: {value: 3.0, units: "1/d"}}
    stoichiometry: {B: -1, P: 1}
positivity_limiter: {%s}
"""


def _model(tmp_path, limiter):
    return aquakin.load_model_from_file(write_yaml(tmp_path, _DECAY % limiter))


def _dcdt(model, C):
    return np.asarray(model.dCdt(jnp.asarray(C), model.default_parameters(), _T, 0))


def test_a_species_is_throttled_below_its_own_threshold_and_the_rest_below_the_shared_one(tmp_path):
    """A = 2e-4 is a fifth of the shared 1e-3 but above its own 1e-6, so it
    decays at its raw rate; at 5e-7, half its own, at half of it. B stays at a
    tenth of the shared threshold throughout."""
    model = _model(tmp_path, "threshold: 1.0e-3, thresholds: {A: 1.0e-6}")
    for A, factor in ((2e-4, 1.0), (5e-7, 0.5)):
        d = _dcdt(model, [A, 1e-4, 0.0])
        np.testing.assert_allclose(d[:2], [-2.0 * A * factor, -3e-4 * 0.1], rtol=1e-12, atol=0)


def test_the_gradient_is_right_on_both_sides_of_the_threshold(tmp_path):
    """dA/dt is -kA A above A's own threshold t and -kA A^2 / t below it, so its
    derivatives in A are -kA and -2 kA A / t."""
    model = _model(tmp_path, "thresholds: {A: 1.0e-6}")

    def rate(A):
        C = jnp.asarray([A, 1.0, 0.0])
        return model.dCdt(C, model.default_parameters(), _T, 0)[0]

    assert float(jax.grad(rate)(2e-6)) == pytest.approx(-2.0, rel=1e-12)
    assert float(jax.grad(rate)(4e-7)) == pytest.approx(-2.0 * 2.0 * 0.4, rel=1e-12)


def test_a_limited_species_stays_in_the_structural_pattern(tmp_path):
    model = _model(tmp_path, "thresholds: {A: 1.0e-6}")
    J = np.asarray(jax.jacfwd(lambda c: model.dCdt(c, model.default_parameters(), _T, 0))(
        jnp.asarray([5e-7, 1e-4, 0.0])))
    assert not np.any((J != 0.0) & ~structural_sparsity_pattern(model))


@pytest.mark.parametrize(("limiter", "message"), [
    ("thresholds: {AA: 1.0e-6}",
     r"positivity_limiter\.thresholds names undeclared species 'AA'\. Did you mean: A\?"),
    ("thresholds: {A: 1.0e-6}, exclude: [A]",
     r"positivity_limiter gives 'A' a threshold and also excludes it"),
    ("thresholds: {A: 0.0}", r"greater than 0"),
    ("thresholds: {A: -1.0e-6}", r"greater than 0"),
    ("thresholds: {A: .inf}", r"finite"),
    ("thresholds: {A: .nan}", r"finite|greater than 0"),
], ids=["undeclared", "excluded", "zero", "negative", "infinite", "nan"])
def test_a_threshold_that_cannot_be_applied_is_refused(tmp_path, limiter, message):
    with pytest.raises(ValueError, match=message):
        _model(tmp_path, limiter)


def test_an_own_threshold_answers_the_default_threshold_warning(tmp_path):
    """The load warning for a default threshold above a consumed species'
    default names B only once A and B are not both given their own."""
    import warnings

    with pytest.warns(aquakin.ModelFileWarning, match=r"species \['B'\]"):
        _model(tmp_path, "thresholds: {A: 1.0e-6}")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _model(tmp_path, "thresholds: {A: 1.0e-6, B: 1.0e-7}")


def test_the_rational_system_reads_each_species_threshold(tmp_path):
    """An operating point with A between its own threshold and the shared one is
    accepted, as the limiter is idle there; below its own it is refused."""
    model = _model(tmp_path, "threshold: 1.0e-3, thresholds: {A: 1.0e-6}")
    rational_system(model, state=[1e-4, 1.0, 1.0])
    with pytest.raises(ValueError, match=r"; A are not"):
        rational_system(model, state=[5e-7, 1.0, 1.0])


def test_a_model_that_extends_another_inherits_the_threshold_and_can_change_it(tmp_path):
    write_yaml(tmp_path, _DECAY % "threshold: 1.0e-3, thresholds: {A: 1.0e-6}")
    base = next(tmp_path.glob("*.yaml"))
    child = tmp_path / "child"
    child.mkdir()
    for limiter, own in (("exclude: [P]", 1e-6), ("thresholds: {A: 1.0e-5}", 1e-5)):
        path = child / "c.yaml"
        path.write_text(f"model: {{name: c, extends: ../{base.name}}}\npositivity_limiter: {{{limiter}}}\n")
        assert aquakin.load_model_from_file(path).positivity_thresholds == ((0, own),)


# --- the shipped models ------------------------------------------------------

LIMITED = [n for n in shipped_model_names() if aquakin.load_model(n).positivity_threshold is not None]


@pytest.mark.parametrize("name", ["asm2d", "asm2d_chemp"])
@pytest.mark.parametrize("alkalinity", [0.5, 0.7])
def test_asm2d_nitrifies_at_its_published_rate_at_low_alkalinity(name, alkalinity):
    """Below 1 mol/m3 of alkalinity ASM2d's own alkalinity switches slow the
    processes; the limiter must not slow them again (#1761). The reaction term
    is the raw ``stoich.T @ rates`` at 0.5 and 0.7 mol/m3."""
    model = aquakin.load_model(name)
    params = model.default_parameters()
    fields = model.default_conditions().fields
    C = model.concentrations({"SALK": alkalinity * 1e-3, "SO2": 2.0, "SNH4": 5.0})
    raw = model.compute_stoich(params).T @ model.rates(C, params, fields, 0)
    got = model.dCdt(C, params, fields, 0)
    i = [model.species_index[s] for s in ("SNH4", "SNO3", "SALK", "XAUT")]
    np.testing.assert_allclose(np.asarray(got)[i], np.asarray(raw)[i], rtol=1e-12, atol=0)


def _per_m3(unit):
    """What 1 of a concentration ``unit`` is in mol/m3 or, for a mass, in g/m3
    (of its own currency: ``g_COD/m3``)."""
    return conversion_factor(unit, "mol/m3" if "mol" in unit else re.sub(r"^[a-z]*g", "g", unit))


@pytest.mark.parametrize("name", LIMITED)
def test_a_shipped_limiter_starts_far_below_every_consumed_species_range(name):
    """A limiter's threshold is at most a hundredth of a gram or a mole per m3
    for every species a process consumes, whatever unit the model writes it
    in, unless the species is excluded. One number in a kmol/m3 state is a
    level real waters reach (#1761)."""
    model = aquakin.load_model(name)
    own = dict(model.positivity_thresholds)
    stoich = np.asarray(model.compute_stoich(model.default_parameters()))
    high = {}
    for i, species in enumerate(model.species):
        if i in model.positivity_excluded or not np.any(stoich[:, i] < 0.0):
            continue
        threshold = own.get(i, model.positivity_threshold) * _per_m3(model.units_of(species))
        if threshold > 1e-2:
            high[species] = threshold
    assert not high, f"{name}: the limiter throttles {high} (g or mol per m3) in their normal range"
