"""The check for a solve that ends far below zero (#2265)."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.core.negative_states import (
    FAR_BELOW_ZERO,
    NegativeStateWarning,
    SavedStates,
    warn_far_below_zero,
)

ATOL, RTOL = 1e-3, 1e-6


def _warned(model, values, start=(1.0, 0.0), *, atol=ATOL, rtol=RTOL, **group):
    """The messages of the check on one result, an empty list for none."""
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        warn_far_below_zero(
            "solve", [SavedStates(model, np.asarray(values), np.asarray(start), atol, **group)], rtol)
    assert all(w.category is NegativeStateWarning for w in told)
    return [str(w.message) for w in told]


@pytest.mark.parametrize("tolerances, warns", [(0.99, False), (1.01, True)])
def test_the_limit_is_in_the_solves_own_tolerances(simple_model, tolerances, warns):
    """``atol + rtol |y|``, with the largest value of the state over the result."""
    low = -tolerances * FAR_BELOW_ZERO * (ATOL + RTOL * 500.0)
    assert bool(_warned(simple_model, [[500.0, 1.0], [low, 1.0]])) is warns


@pytest.mark.parametrize("rtol", [1e-6, 1e-3, 1e-2, 0.1])
def test_a_loose_rtol_does_not_excuse_the_depth_itself(simple_model, rtol):
    """The tolerance is of the largest value, 1, not of the negative one, against which
    no depth passes ``1/rtol``."""
    assert _warned(simple_model, [[1.0, 0.0], [-999.0, 0.0]], rtol=rtol)


def test_a_dip_that_recovers_is_not_reported(simple_model):
    """The equations can take a species below zero for a while; a state that ran away
    does not come back."""
    assert not _warned(simple_model, [[1.0, 0.0], [-5.0, 0.0], [2.0, 0.0]])
    message, = _warned(simple_model, [[1.0, 0.0], [2.0, 0.0], [-5.0, 0.0]])
    assert "where no amount can be: A of model 'simple_decay'. " in message


def test_a_state_given_far_below_zero_is_not_reported(simple_model):
    """It is of a kind that may be negative, or was given so."""
    assert not _warned(simple_model, [[-5.0, 0.0], [-9.0, 0.0]], start=[-5.0, 0.0])


def test_a_charge_balance_may_be_negative():
    """An alkalinity by its name, and a species declared as charge alone."""
    import aquakin

    asm1 = aquakin.load_model("asm1")
    low = np.ones((2, asm1.n_species))
    low[1, asm1.species_index["SALK"]] = -5.0
    assert not _warned(asm1, low, np.ones(asm1.n_species))
    low[1, asm1.species_index["SNH"]] = -5.0
    message, = _warned(asm1, low, np.ones(asm1.n_species))
    assert ": SNH of model 'asm1'. " in message


def test_a_column_that_is_no_concentration_is_not_checked(simple_model):
    assert not _warned(simple_model, [[-5.0, 0.0]], species=[None, "B"])
    assert _warned(simple_model, [[-5.0, 0.0]], species=["A", "B"])


def test_of_many_places_the_deepest_is_named_once(simple_model):
    values = np.ones((2, 4, 2))
    values[1, 1, 0], values[1, 3, 0] = -5.0, -7.0
    message, = _warned(simple_model, values, np.ones((4, 2)), where=lambda k: f"cell {k}")
    assert ": A of model 'simple_decay' in cell 3. " in message


def test_each_place_may_have_its_own_tolerance(simple_model):
    values = np.ones((1, 2, 2))
    values[0, :, 0] = -5.0
    message, = _warned(simple_model, values, np.ones((2, 2)), atol=np.array([[1e-3] * 2, [1.0] * 2]),
                       where=lambda k: f"cell {k}")
    assert "in cell 0" in message


@pytest.mark.parametrize("low, warns", [(-9e-7, False), (-1.1e-6, True)])
@pytest.mark.parametrize("beside", ["another state", "the model's defaults"])
def test_a_negligible_amount_is_not_far_below_zero(simple_model, low, warns, beside):
    """A species that starts at zero has a tolerance near round-off, so what one step
    leaves is hundreds of them: it is nothing beside the largest concentration (1)."""
    others = 1.0 if beside == "another state" else 0.0
    assert float(simple_model.default_concentrations().max()) == 1.0
    assert bool(_warned(simple_model, [[others, 0.0], [others, low]], start=[others, 0.0], atol=1e-12)) is warns


@pytest.mark.parametrize("shape", [(0, 2), (1, 0, 2)], ids=["no times", "no cells"])
def test_an_empty_result_is_passed_over(simple_model, shape):
    assert not _warned(simple_model, np.ones(shape), np.ones(shape[1:]))


def test_nothing_is_said_under_a_trace(simple_model):
    @jax.jit
    def check(values):
        warn_far_below_zero("solve", [SavedStates(simple_model, values, jnp.ones(2), ATOL)], RTOL)
        return values

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check(jnp.array([[-5.0, 0.0]]))


def test_the_message_gives_the_cause_the_model_allows(simple_model):
    """A model without the clip can run away; one with it was taken there by its
    equations, which is no failure of the solver."""
    import dataclasses

    unclipped, = _warned(simple_model, [[-5.0, 0.0]])
    assert "run away" in unclipped and "run out" not in unclipped
    clipped, = _warned(dataclasses.replace(simple_model, clip_negative_states=True), [[-5.0, 0.0]])
    assert "the model's own equations" in clipped and "run away" not in clipped


def test_a_long_list_is_cut_short():
    import aquakin

    asm1 = aquakin.load_model("asm1")
    message, = _warned(asm1, -np.ones((1, asm1.n_species)), np.ones(asm1.n_species))
    assert message.count("of model 'asm1'") == 3 and " and others. " in message


def test_a_loop_of_solves_is_told_once(simple_model):
    """Python repeats a warning whose text differs, so the text holds no value."""
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("default")
        for low in np.linspace(-5.0, -50.0, 20):
            warn_far_below_zero("solve", [SavedStates(simple_model, [[low, 0.0]], np.ones(2), ATOL)], RTOL)
    assert len(told) == 1
