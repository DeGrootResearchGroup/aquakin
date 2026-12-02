"""The positivity limiter's ``exclude`` list: the species it leaves alone.

The limiter scales a species' net consumption by ``C / max(C, threshold)``.
A species listed in ``positivity_limiter.exclude`` keeps its net term unscaled,
while every other species is still limited. Checked against the hand-computed
terms of two independent first-order decays, both below the threshold.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from tests.helpers import write_yaml

_MODEL = """
model: {name: two_decays, version: "1.0", description: "Two first-order decays."}
species:
  - {name: A, units: mol/m3, default_concentration: 1.0e-4}
  - {name: B, units: mol/m3, default_concentration: 0.0}
  - {name: D, units: mol/m3, default_concentration: 1.0e-4}
  - {name: E, units: mol/m3, default_concentration: 0.0}
conditions:
  - {name: T, default: 293.15}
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


def _model(tmp_path, exclude):
    return aquakin.load_model_from_file(write_yaml(tmp_path, _MODEL.replace("{exclude}", exclude)))


def test_an_excluded_species_keeps_its_net_term_and_the_others_are_limited(tmp_path):
    """With ``exclude: [A]`` and A = D = 1e-4 (a tenth of the threshold), A's
    consumption is the raw ``-kA * A`` while D's is scaled by ``D / threshold``.
    The products pass through unscaled, so A's reaction conserves A + B and
    D's does not."""
    model = _model(tmp_path, "[A]")
    C = model.default_concentrations()
    d = np.asarray(model.dCdt(C, model.default_parameters(), {"T": jnp.asarray([293.15])}, 0))
    a = d_ = 1.0e-4
    expected = [-2.0 * a, 2.0 * a, -3.0 * d_ * (d_ / 1.0e-3), 3.0 * d_]
    np.testing.assert_allclose(d, expected, rtol=1e-12, atol=0)


def test_no_exclusion_limits_every_species(tmp_path):
    """Without ``exclude`` both consumptions are scaled by ``C / threshold``,
    as before the option existed."""
    model = _model(tmp_path, "[]")
    assert model.positivity_excluded == ()
    d = np.asarray(
        model.dCdt(
            model.default_concentrations(),
            model.default_parameters(),
            {"T": jnp.asarray([293.15])},
            0,
        )
    )
    np.testing.assert_allclose(d[[0, 2]], [-2.0e-4 * 0.1, -3.0e-4 * 0.1], rtol=1e-12, atol=0)


def test_excluding_an_undeclared_species_is_refused_with_a_suggestion(tmp_path):
    with pytest.raises(
        ValueError,
        match=r"positivity_limiter\.exclude names undeclared species 'AA'\. Did you mean: A\?",
    ):
        _model(tmp_path, "[AA]")
