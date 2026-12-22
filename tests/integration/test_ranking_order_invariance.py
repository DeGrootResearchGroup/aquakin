"""Ranking candidate experiments does not depend on the order they are listed in
(#1611, step 1).

``rank_experiments`` groups candidates that share a structure and compiles one
evaluation per group from its first member, so anything that differs between
members but is left out of the grouping takes the first member's value, and
the scores then follow the order of the list (#1634: ``sigma_units``). Here
four candidates that share a structure but differ in ``sigma``,
``sigma_units`` and the initial ``A`` are ranked in every rotation of the
list, and each must get the same score in every order: its own closed form.

For first-order decay ``A -> B`` observed through ``A`` with only ``k``
estimated, one sample at ``t`` carries the information
``(t A0 exp(-k t) / sigma)**2`` about ``k`` (``sigma`` in the model's mol/L),
so the D-criterion of a one-sample design is its logarithm.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import Experiment
from tests.decay_fits import A0, SIGMA, K

T_SAMPLE = 4.0

#: Each candidate: the initial A, sigma in its own unit, that unit's factor to
#: the model's mol/L, and its sigma_units (None: the model's own).
CANDIDATES = {
    "plain": (A0, SIGMA, 1.0, None),
    "mmol": (A0, SIGMA, 1e-3, {"A": "mmol/L"}),
    "noisier": (A0, 2.0 * SIGMA, 1.0, None),
    "half_dose": (0.5 * A0, SIGMA, 1.0, None),
}


def _experiment(a0, sigma, units):
    return Experiment(
        jnp.asarray([a0, 0.0]),
        jnp.asarray([T_SAMPLE]),
        sigma=sigma,
        observed_species=["A"],
        sigma_units=units,
    )


def _closed_form(a0, sigma, factor):
    return float(np.log((T_SAMPLE * a0 * np.exp(-K * T_SAMPLE) / (sigma * factor)) ** 2))


NAMES = list(CANDIDATES)
ROTATIONS = [NAMES[i:] + NAMES[:i] for i in range(len(NAMES))]


@pytest.mark.parametrize("order", ROTATIONS, ids=lambda o: o[0] + "_first")
def test_each_candidate_scores_its_own_closed_form_in_any_order(decay_reactor, decay_params, order):
    """Ranked with each candidate first in turn, every candidate's score is its
    own closed-form D-criterion, so no score depends on the list's order."""
    experiments = [_experiment(*(CANDIDATES[n][i] for i in (0, 1, 3))) for n in order]
    ranked = aquakin.rank_experiments(decay_reactor, experiments, ["A_to_B.k"], params=decay_params)
    scores = {order[c.index]: c.value for c in ranked}
    assert set(scores) == set(NAMES)
    for name, (a0, sigma, factor, _) in CANDIDATES.items():
        assert scores[name] == pytest.approx(_closed_form(a0, sigma, factor), rel=1e-6), name
