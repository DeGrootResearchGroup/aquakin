"""What a fit warns of names the user's own call, not a line of the package."""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import OptimizerConfig
from aquakin.plant import CSTRUnit, Plant

K = "A_to_B.k"
T_OBS = np.linspace(0.5, 5.0, 8)
OBS = np.exp(-0.9 * T_OBS)
A0 = jnp.asarray([1.0, 0.0])
ON_BOUND = "ended on an "
START_OUTSIDE = "lies outside its bounds"


def _named_files(told, says):
    """The files that the warnings saying ``says`` name."""
    return {w.filename for w in told if says in str(w.message)}


def _fit(reactor, free, start, **kw):
    kw.setdefault("laplace", False)
    return aquakin.calibrate(
        reactor, A0, OBS, T_OBS, free, observed_species=["A"], priors=None,
        initial_params=jnp.asarray(start), **kw,
    )  # fmt: skip


@pytest.mark.parametrize("says", [ON_BOUND, START_OUTSIDE])
def test_a_reactor_fit_against_a_bound(shared_decay_reactor, says):
    """The data's rate, 0.9, and the start, 0.7, are above the upper bound."""
    with pytest.warns(RuntimeWarning, match=says) as told:
        fit = _fit(shared_decay_reactor, [K], [0.7], optimizer=OptimizerConfig(bounds={K: (0.1, 0.5)}))
    assert fit.at_bound == {K: "upper"}
    assert _named_files(told, says) == {__file__}


def test_a_plant_fit_against_a_bound(simple_model):
    """The tank's volume is also given a bound that the tank cannot run at."""
    plant, name = Plant("tank", time_unit="s"), f"simple_decay.{K}"
    plant.add_unit(
        CSTRUnit("tank", simple_model, 100.0, ["in"], conditions={"T": 293.15}, size_parameters=True)
    )
    plant.add_influent("feed", simple_model.influent({"A": 1.0}, Q=10.0), to="tank.in")
    sol = plant.solve(t_span=(0.0, 5.0), t_eval=T_OBS, params=plant.parameter_values({name: 0.9}))
    with pytest.warns(RuntimeWarning, match=ON_BOUND) as told:
        fit = plant.calibrate(
            sol.C_named("tank", "A"), T_OBS, [name, "tank.volume"], target="tank", observed_channels=["A"],
            params=plant.parameter_values({name: 0.7}), priors=None,
            optimizer=OptimizerConfig(bounds={name: (0.1, 0.5), "tank.volume": (-5.0, 200.0)}),
        )  # fmt: skip
    assert fit.at_bound[name] == "upper"
    for says in (ON_BOUND, START_OUTSIDE, "wider than its unit can run at"):
        assert _named_files(told, says) == {__file__}


def test_a_start_whose_solve_fails(shared_decay_reactor):
    """``A`` grows without limit at a rate constant of -1000, and the solve fails."""
    starts = OptimizerConfig(use_model_bounds=False, starts=[{K: 0.7}, {K: -1000.0}])
    with pytest.warns(RuntimeWarning, match="the forward solve failed in 1 of 2") as told:
        fit = _fit(shared_decay_reactor, [K], [0.7], optimizer=starts)
    assert fit.params_named[K] == pytest.approx(0.9, rel=1e-4)
    assert _named_files(told, "the forward solve failed") == {__file__}


def test_parameters_the_data_do_not_tell_apart(two_rate_reactor):
    """Only the sum of the two rate constants is seen."""
    with pytest.warns(RuntimeWarning, match="standard deviation is inf") as told:
        _fit(
            two_rate_reactor, ["A_to_B.k1", "A_to_B.k2"], [0.3, 0.4],
            loss="nll", sigma=0.01, laplace=True,
        )  # fmt: skip
    assert _named_files(told, "standard deviation is inf") == {__file__}


def test_pools_held_in_the_posterior(shared_decay_reactor):
    with pytest.warns(UserWarning, match="hold them at their fitted values") as told:
        _fit(
            shared_decay_reactor, [K], [0.7],
            loss="nll", sigma=0.01, laplace=True, free_ic=aquakin.FreeICConfig(["A"]),
        )  # fmt: skip
    assert _named_files(told, "hold them at their fitted values") == {__file__}
