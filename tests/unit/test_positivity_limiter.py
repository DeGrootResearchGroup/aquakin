"""The positivity limiter: each process throttled by its most-depleted reactant.

The limiter multiplies each process rate by the smallest ``C / max(C, threshold)``
over the species the process consumes in the direction it runs, so every
species in the process moves by the same factor and each reaction stays
balanced. A species in ``positivity_limiter.exclude`` never counts as depleted.
Checked against hand-computed terms, and the structural Jacobian pattern the
coloured solvers use against the Jacobian itself.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.integrate.colored_jacobian import structural_sparsity_pattern
from tests.helpers import write_yaml

_DECAYS = """
model: {name: two_decays, version: "1.0", description: "Two first-order decays."}
species:
  - {name: A, units: mol/m3, default_concentration: 1.0e-4}
  - {name: B, units: mol/m3, default_concentration: 0.0}
  - {name: D, units: mol/m3, default_concentration: 1.0e-4}
  - {name: E, units: mol/m3, default_concentration: 0.0}
conditions:
  - {name: T, units: K, default: 293.15}
reactions:
  - name: A_to_B
    rate: "kA * [A]"
    parameters: {kA: {value: 2.0, units: "1/d"}}
    stoichiometry: {A: -1, B: 1}
  - name: D_to_E
    rate: "kD * [D]"
    parameters: {kD: {value: 3.0, units: "1/d"}}
    stoichiometry: {D: -1, E: 1}
positivity_limiter:
  threshold: 1.0e-3
  exclude: {exclude}
"""

# A reversible A <-> B, and A + C -> P whose rate does not read C.
_COUPLED = """
model: {name: coupled, version: "1.0", description: "Reversible and two-reactant processes."}
species:
  - {name: A, units: mol/m3, default_concentration: 1.0}
  - {name: B, units: mol/m3, default_concentration: 1.0e-4}
  - {name: C, units: mol/m3, default_concentration: 2.0e-4}
  - {name: P, units: mol/m3, default_concentration: 0.0}
conditions:
  - {name: T, units: K, default: 293.15}
reactions:
  - name: A_B_exchange
    rate: "kf * [A] - kb * [B]"
    parameters:
      kf: {value: 1.0, units: "1/d"}
      kb: {value: 1.0e5, units: "1/d"}
    stoichiometry: {A: -1, B: 1}
  - name: A_C_to_P
    rate: "k * [A]"
    parameters: {k: {value: 0.5, units: "1/d"}}
    stoichiometry: {A: -1, C: -1, P: 1}
positivity_limiter:
  threshold: 1.0e-3
"""

_T = {"T": jnp.asarray([293.15])}


def _model(tmp_path, body):
    return aquakin.load_model_from_file(write_yaml(tmp_path, body))


def _reaction_term(model, C=None):
    C = model.default_concentrations() if C is None else C
    return np.asarray(model.dCdt(C, model.default_parameters(), _T, 0))


def test_an_excluded_species_keeps_its_net_term_and_the_others_are_limited(tmp_path):
    """With ``exclude: [A]`` and A = D = 1e-4 (a tenth of the threshold),
    A -> B runs at its raw rate ``kA * A`` while D -> E is scaled by
    ``D / threshold`` -- its product as well as its reactant, so A + B and
    D + E are both conserved."""
    d = _reaction_term(_model(tmp_path, _DECAYS.replace("{exclude}", "[A]")))
    a = 1.0e-4
    np.testing.assert_allclose(
        d, [-2.0 * a, 2.0 * a, -3.0 * a * 0.1, 3.0 * a * 0.1], rtol=1e-12, atol=0
    )


def test_no_exclusion_limits_every_species(tmp_path):
    """Without ``exclude`` both decays are scaled by ``C / threshold = 0.1``,
    products included."""
    model = _model(tmp_path, _DECAYS.replace("{exclude}", "[]"))
    assert model.positivity_excluded == ()
    np.testing.assert_allclose(
        _reaction_term(model), [-2.0e-5, 2.0e-5, -3.0e-5, 3.0e-5], rtol=1e-12, atol=0
    )


def test_the_most_depleted_reactant_sets_the_factor_even_if_the_rate_ignores_it(tmp_path):
    """A + C -> P at A = 1 and C = 2e-4: the rate ``k * [A]`` does not read C,
    but C is the most-depleted reactant, so the process runs at
    ``0.2 * k * A`` and P gains exactly what A and C each lose."""
    model = _model(tmp_path, _COUPLED)
    params = model.default_parameters()
    r = np.asarray(model.rates(model.default_concentrations(), params, _T, 0))
    d = _reaction_term(model)
    i = model.species_index
    # A_B_exchange runs backwards (1 - 1e5 * 1e-4 = -9), consuming B at 0.1 of
    # the threshold, so it is scaled by 0.1; A_C_to_P is scaled by C / thr = 0.2.
    np.testing.assert_allclose(r, [-9.0, 0.5], rtol=1e-12, atol=0)
    np.testing.assert_allclose(d[i["P"]], 0.2 * 0.5, rtol=1e-12, atol=0)
    np.testing.assert_allclose(d[i["C"]], -0.2 * 0.5, rtol=1e-12, atol=0)
    np.testing.assert_allclose(d[i["B"]], -9.0 * 0.1, rtol=1e-12, atol=0)
    np.testing.assert_allclose(d[i["A"]], 9.0 * 0.1 - 0.2 * 0.5, rtol=1e-12, atol=0)


def test_a_species_only_produced_is_not_throttled_by_its_own_level(tmp_path):
    """P is only ever produced, at 0 < threshold, and A + C -> P keeps running
    at C's factor: a product's level never throttles the process making it."""
    model = _model(tmp_path, _COUPLED)
    C = model.default_concentrations().at[model.species_index["C"]].set(0.5)
    d = _reaction_term(model, C)
    np.testing.assert_allclose(d[model.species_index["P"]], 0.5, rtol=1e-12, atol=0)


def test_structural_pattern_covers_the_limited_jacobian(tmp_path):
    """The coloured solvers trust ``structural_sparsity_pattern`` to contain
    every Jacobian nonzero. Under the limiter a process also depends on each
    reactant its rate does not read (C in A + C -> P), so the pattern must hold
    those entries: every nonzero of the forward-AD Jacobian at a state with C
    below the threshold lies inside it, including dP/dC."""
    model = _model(tmp_path, _COUPLED)
    params = model.default_parameters()
    J = np.asarray(jax.jacfwd(lambda c: model.dCdt(c, params, _T, 0))(model.default_concentrations()))
    pattern = structural_sparsity_pattern(model)
    i = model.species_index
    assert J[i["P"], i["C"]] != 0.0
    assert not np.any((J != 0.0) & ~pattern)


def test_excluding_an_undeclared_species_is_refused_with_a_suggestion(tmp_path):
    with pytest.raises(
        ValueError,
        match=r"positivity_limiter\.exclude names undeclared species 'AA'\. Did you mean: A\?",
    ):
        _model(tmp_path, _DECAYS.replace("{exclude}", "[AA]"))


_MOLAR = """
model: {name: molar_decay}
species:
  - {name: A, units: mol/L, default_concentration: 1.0e-5}
  - {name: B, units: mol/L}
reactions:
  - name: A_to_B
    rate: "k * [A]"
    parameters: {k: {value: 0.1, units: "1/s"}}
    stoichiometry: {A: -1, B: 1}
positivity_limiter: {%s}
"""


def test_default_threshold_above_a_consumed_default_warns(tmp_path):
    """`positivity_limiter: {}` on a mol/L model throttles A = 1e-5 to a hundredth
    (dA/dt = -1e-8 for -1e-6, #1483): a load warning says so, and setting the
    threshold as it advises gives the unthrottled -k [A] with no warning."""
    import warnings

    with pytest.warns(UserWarning, match=r"default threshold 0\.001 .* species \['A'\]"):
        throttled = _model(tmp_path, _MOLAR % "")
    np.testing.assert_allclose(_reaction_term(throttled)[0], -1.0e-8, rtol=1e-12, atol=0)
    (tmp_path / "set").mkdir()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        net = _model(tmp_path / "set", _MOLAR % "threshold: 1.0e-8")
    np.testing.assert_allclose(_reaction_term(net)[0], -1.0e-6, rtol=1e-12, atol=0)


def test_excluding_the_low_species_as_the_warning_advises_silences_it(tmp_path):
    """The warning's other advice: with A under `exclude`, the default threshold
    no longer throttles it, so dA/dt is the unthrottled -k [A] and nothing warns."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        net = _model(tmp_path, _MOLAR % "exclude: [A]")
    np.testing.assert_allclose(_reaction_term(net)[0], -1.0e-6, rtol=1e-12, atol=0)
