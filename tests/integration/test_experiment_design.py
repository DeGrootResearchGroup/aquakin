"""Integration tests for optimal experiment design.

For first-order decay ``A -> B`` observed through ``A(t) = A0 exp(-k t)`` with
only ``k`` estimated, one sample at time ``t`` carries information
``(t A0 exp(-k t) / sigma)^2`` about ``k``. Its D-criterion is maximised at
``t = 1/k``; averaged over draws of ``k`` (in log form) it is maximised at
``t = 1 / mean(k)``.
"""

import shutil

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from scipy.optimize import OptimizeResult

import aquakin
from aquakin import Experiment, FreeICConfig
from aquakin.integrate.experiment_design import (
    _HALVINGS,
    _design_program,
    _DesignLayout,
    _DesignProgram,
    _DesignWindow,
    _gaps_from_times,
    _moved_samples,
    _slsqp_design,
    _times_from_gaps,
)
from aquakin.integrate.fisher import _FisherSetup
from aquakin.study import create_study, run_study
from tests import jit_maps
from tests.conftest import EXAMPLES
from tests.decay_fits import A0, SIGMA, K


@pytest.fixture(scope="module")
def _tests_since_release():
    """The tests run since the last release, as a one-item list."""
    return [0]


@pytest.fixture(autouse=True)
def _release_every_few_tests(_tests_since_release):
    """Drop the compiled programs after every eighth test. A design compiles
    nested-derivative solves: kept to the module's end they tripled its peak
    memory, and dropped after each test the next one compiled again much that
    the two have in common."""
    yield
    _tests_since_release[0] += 1
    if _tests_since_release[0] == 8:
        _tests_since_release[0] = 0
        jit_maps.release_compiled_programs()


def _exp(times, a0=A0, **kw):
    return Experiment(
        jnp.asarray([a0, 0.0]),
        jnp.asarray(times, dtype=float),
        sigma=SIGMA,
        observed_species=["A"],
        **kw,
    )


def _info(t, a0=A0, k=K):
    """Information about k from one sample at t."""
    return (t * a0 * np.exp(-k * t) / SIGMA) ** 2


# ---------- criteria ----------


def test_design_criterion_values():
    F = np.array([[4.0, 1.0], [1.0, 2.0]])
    w = np.linalg.eigvalsh(F)
    crit = aquakin.design_criterion
    assert crit(F, "D") == pytest.approx(np.log(np.linalg.det(F)))
    assert crit(F, "A") == pytest.approx(np.trace(np.linalg.inv(F)))
    assert crit(F, "E") == pytest.approx(w[0])
    assert crit(F, "modified_E") == pytest.approx(w[1] / w[0])
    # Subset: the Schur complement 4 - 1^2 / 2.
    assert crit(F, "D", subset=["a"], names=["a", "b"]) == pytest.approx(np.log(3.5))
    assert crit(F, "D", subset=["a", "b"], names=["a", "b"]) == pytest.approx(crit(F, "D"))

    S = np.ones((2, 2))
    assert crit(S, "D") == -np.inf
    assert crit(S, "A") == np.inf
    assert crit(S, "modified_E") == np.inf
    assert crit(S, "E") == pytest.approx(0.0, abs=1e-12)


def test_round_off_eigenvalue_counts_as_singular():
    # A null direction computed in floating point has an eigenvalue of
    # round-off size and either sign. Both signs must score as singular, as
    # identifiability reports them, rather than a finite D for the positive one.
    crit = aquakin.design_criterion
    v = np.array([1.0, 0.3])
    for tiny in (1e-14, -1e-14):
        F = np.outer(v, v) + tiny * np.eye(2)
        assert crit(F, "D") == -np.inf
        assert crit(F, "A") == np.inf
        assert crit(F, "modified_E") == np.inf
        assert crit(F, "E") == 0.0
    # A small but genuine eigenvalue is still scored normally.
    F = np.diag([1.0, 1e-8])
    assert crit(F, "D") == pytest.approx(np.log(1e-8))
    assert crit(F, "E") == pytest.approx(1e-8)


def test_design_criterion_from_fisher_information(shared_decay_reactor, decay_params):
    fim = aquakin.fisher_information(
        shared_decay_reactor, _exp([2.0, 6.0]), ["A_to_B.k"], params=decay_params, free_ic=FreeICConfig(["A"])
    )
    assert aquakin.design_criterion(fim) == pytest.approx(np.log(np.linalg.det(fim.matrix)))
    F = fim.matrix
    schur = F[0, 0] - F[0, 1] ** 2 / F[1, 1]
    assert aquakin.design_criterion(fim, subset=["A_to_B.k"]) == pytest.approx(np.log(schur))


def test_design_criterion_validation():
    with pytest.raises(ValueError, match="Unknown criterion"):
        aquakin.design_criterion(np.eye(2), "Z")
    with pytest.raises(ValueError, match="names="):
        aquakin.design_criterion(np.eye(2), subset=["a"])
    with pytest.raises(KeyError, match="Unknown subset name"):
        aquakin.design_criterion(np.eye(2), subset=["z"], names=["a", "b"])


# ---------- candidate ranking ----------


def test_rank_experiments_orders_by_information(shared_decay_reactor, decay_params):
    cands = [_exp([1.0]), _exp([4.0]), _exp([10.0])]
    ranked = aquakin.rank_experiments(shared_decay_reactor, cands, ["A_to_B.k"], params=decay_params)
    assert [c.index for c in ranked] == [1, 2, 0]
    assert ranked[0].value == pytest.approx(np.log(_info(4.0)), rel=1e-6)
    assert all(c.improvement is None for c in ranked)

    # With a base, the improvement is the gain in log det.
    ranked = aquakin.rank_experiments(
        shared_decay_reactor, cands, ["A_to_B.k"], base=[_exp([2.0])], params=decay_params
    )
    gain = np.log((_info(2.0) + _info(4.0)) / _info(2.0))
    assert ranked[0].index == 1
    assert ranked[0].improvement == pytest.approx(gain, rel=1e-6)

    # A is smaller-is-better: the best candidate has the smallest value and a
    # positive improvement.
    ranked = aquakin.rank_experiments(
        shared_decay_reactor, cands, ["A_to_B.k"], base=[_exp([2.0])], params=decay_params, criterion="A"
    )
    assert ranked[0].index == 1
    assert ranked[0].value == pytest.approx(1.0 / (_info(2.0) + _info(4.0)), rel=1e-5)
    assert ranked[0].improvement > 0.0
    assert ranked[0].value < ranked[-1].value


@pytest.mark.parametrize("b_first", [False, True])
def test_rank_experiments_scores_each_candidate_in_its_sigma_units(
    shared_decay_reactor, decay_params, b_first
):
    """Two candidates alike but for ``sigma_units`` are scored each in its own
    unit, whatever their order (issue #1634): ``b``'s sigma in mmol/L is 1000
    times smaller in the model's mol/L, so its information is 1e6 times
    larger, a D gain of ``log(1e6)``. Both used to get the first one's score."""
    a = _exp([4.0])
    b = _exp([4.0], sigma_units={"A": "mmol/L"})
    cands = [b, a] if b_first else [a, b]
    ranked = aquakin.rank_experiments(shared_decay_reactor, cands, ["A_to_B.k"], params=decay_params)
    value = {cands[c.index] is b: c.value for c in ranked}
    assert value[False] == pytest.approx(np.log(_info(4.0)), rel=1e-6)
    assert value[True] == pytest.approx(np.log(_info(4.0) * 1e6), rel=1e-6)


def _pool_information(times):
    """Information about ``log A0`` with ``A = A0 exp(-(k1 + k2) t)`` sampled at
    ``times`` and both rates unknown: only their sum is seen, so they take from
    ``A0`` what one rate would."""
    t = np.asarray(times)
    y = np.exp(-t) / SIGMA  # k1 + k2 = 1, A0 = 1
    pool, rate = y, -t * y
    return pool @ pool - (pool @ rate) ** 2 / (rate @ rate)


_POOL = dict(free_ic=FreeICConfig(["A"]), subset=["ic[0].A"])
_RATES = ["A_to_B.k1", "A_to_B.k2"]


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1), (1, 2, 0)])
def test_rank_experiments_scores_a_subset_beside_rates_only_seen_as_a_sum(two_rate_reactor, order):
    """The two rates are nuisances only their sum of which is seen. Each score
    is the closed form, and the order does not depend on the candidates' (#2079)."""
    times = [[1.0, 2.0], [0.1, 2.0], [0.5, 1.5]]
    cands = [_exp(times[i], a0=1.0) for i in order]
    ranked = aquakin.rank_experiments(two_rate_reactor, cands, _RATES, **_POOL)
    expected = [np.log(_pool_information(t)) for t in times]
    assert [order[c.index] for c in ranked] == list(np.argsort(expected)[::-1])
    for c in ranked:
        assert c.value == pytest.approx(expected[order[c.index]], rel=1e-6)


def test_optimize_experiment_for_a_subset_beside_rates_only_seen_as_a_sum(two_rate_reactor):
    """The search starts and climbs where the nuisances are not determined: for
    the pool the best first sample is the earliest one allowed."""
    res = aquakin.optimize_experiment(
        two_rate_reactor, _exp([1.0, 2.0], a0=1.0), _RATES, time_bounds=(0.1, 5.0), **_POOL
    )
    best = max(
        (np.log(_pool_information([0.1, t])), t) for t in np.linspace(0.2, 5.0, 4801)
    )
    assert res.value == pytest.approx(best[0], abs=1e-4)
    assert float(res.experiments[0].t_obs[0]) == pytest.approx(0.1, abs=1e-6)


def test_rank_experiments_draws_and_subset(shared_decay_reactor, decay_params, simple_model):
    draws = jnp.stack([decay_params.at[0].set(0.2), decay_params.at[0].set(0.3)])
    ranked = aquakin.rank_experiments(
        shared_decay_reactor, [_exp([4.0]), _exp([1.0])], ["A_to_B.k"], param_draws=draws
    )
    expected = np.mean([np.log(_info(4.0, k=k)) for k in (0.2, 0.3)])
    assert ranked[0].index == 0
    assert ranked[0].value == pytest.approx(expected, rel=1e-6)

    # Ds on the rate with the candidate's pool as nuisance.
    ranked = aquakin.rank_experiments(
        shared_decay_reactor,
        [_exp([2.0, 6.0])],
        ["A_to_B.k"],
        params=decay_params,
        free_ic=FreeICConfig(["A"]),
        subset=["A_to_B.k"],
    )
    fim = aquakin.fisher_information(
        shared_decay_reactor, _exp([2.0, 6.0]), ["A_to_B.k"], params=decay_params, free_ic=FreeICConfig(["A"])
    )
    assert ranked[0].value == pytest.approx(
        aquakin.design_criterion(fim, subset=["A_to_B.k"]), rel=1e-6
    )

    with pytest.raises(ValueError, match="at least one"):
        aquakin.rank_experiments(shared_decay_reactor, [], ["A_to_B.k"])
    with pytest.raises(ValueError, match="param_draws has"):
        aquakin.rank_experiments(shared_decay_reactor, [_exp([1.0])], ["A_to_B.k"], param_draws=jnp.ones(3))


# ---------- gradient-based optimisation ----------


def test_d_optimal_single_time_is_one_over_k(shared_decay_reactor, decay_params):
    res = aquakin.optimize_experiment(
        shared_decay_reactor, _exp([1.0]), ["A_to_B.k"], params=decay_params, time_bounds=(0.1, 20.0)
    )
    assert res.success
    assert float(res.experiments[0].t_obs[0]) == pytest.approx(1.0 / K, rel=1e-4)
    assert res.value == pytest.approx(np.log(_info(1.0 / K)), rel=1e-6)
    assert res.initial_value == pytest.approx(np.log(_info(1.0)), rel=1e-6)


def test_robust_design_over_draws(shared_decay_reactor, decay_params):
    draws = jnp.stack([decay_params.at[0].set(0.2), decay_params.at[0].set(0.3)])
    res = aquakin.optimize_experiment(
        shared_decay_reactor, _exp([1.0]), ["A_to_B.k"], param_draws=draws, time_bounds=(0.1, 20.0)
    )
    assert float(res.experiments[0].t_obs[0]) == pytest.approx(1.0 / 0.25, rel=1e-4)


def test_min_spacing_is_respected(shared_decay_reactor, decay_params):
    res = aquakin.optimize_experiment(
        shared_decay_reactor,
        _exp([1.0, 8.0]),
        ["A_to_B.k"],
        params=decay_params,
        time_bounds=(0.1, 20.0),
        min_spacing=2.0,
    )
    t = np.asarray(res.experiments[0].t_obs)
    assert t[1] - t[0] == pytest.approx(2.0, abs=1e-5)  # both want t = 4: the gap binds
    assert t[0] < 1.0 / K < t[1]
    assert res.value > res.initial_value


def test_initial_concentration_goes_to_its_bound(shared_decay_reactor, decay_params):
    """Information about k grows with A0^2, so A0 moves to its upper bound."""
    res = aquakin.optimize_experiment(
        shared_decay_reactor,
        _exp([4.0]),
        ["A_to_B.k"],
        params=decay_params,
        optimize_times=False,
        initial_bounds={"A": (0.5, 3.0)},
    )
    assert float(res.experiments[0].C0[0]) == pytest.approx(3.0)
    np.testing.assert_allclose(res.experiments[0].t_obs, [4.0])
    assert res.value - res.initial_value == pytest.approx(2.0 * np.log(3.0 / A0), rel=1e-6)


def test_initial_bounds_keyed_by_experiment(shared_decay_reactor, decay_params):
    """Bounds keyed ``(experiment, species)`` free that experiment's
    concentration only: the other keeps its A0."""
    keyed = aquakin.optimize_experiment(
        shared_decay_reactor,
        [_exp([4.0]), _exp([4.0])],
        ["A_to_B.k"],
        params=decay_params,
        optimize_times=False,
        initial_bounds={(1, "A"): (0.5, 3.0)},
    )
    assert float(keyed.experiments[0].C0[0]) == pytest.approx(A0)
    assert float(keyed.experiments[1].C0[0]) == pytest.approx(3.0)


def test_base_and_time_unit(shared_decay_reactor, decay_params):
    """With a fixed base the new sample still goes to t = 1/k; in minutes that
    is (1/k)/60."""
    res = aquakin.optimize_experiment(
        shared_decay_reactor,
        _exp([1.0 / 60.0], time_unit="min"),
        ["A_to_B.k"],
        params=decay_params,
        base=[_exp([2.0])],
        time_bounds=(0.001, 0.3),
    )
    assert float(res.experiments[0].t_obs[0]) == pytest.approx(1.0 / K / 60.0, rel=1e-4)
    assert res.value == pytest.approx(np.log(_info(2.0) + _info(1.0 / K)), rel=1e-6)


def test_minimized_criterion_improves(shared_decay_reactor, decay_params):
    """A criterion where smaller is better (A) is minimized, as D is maximized
    in the tests above. E and modified-E differ from these only in the final
    expression of the eigenvalues, whose values ``test_design_criterion_values``
    pins."""
    res = aquakin.optimize_experiment(
        shared_decay_reactor,
        _exp([1.0, 2.0, 3.0]),
        ["A_to_B.k"],
        params=decay_params,
        free_ic=FreeICConfig(["A"]),
        criterion="A",
        time_bounds=(0.1, 20.0),
        min_spacing=0.5,
    )
    assert res.value < res.initial_value


# ---------- compiled-program reuse ----------


def test_repeat_optimize_compiles_nothing(decay_reactor, decay_params, xla_compiles):
    """A second call with the same structure reuses the compiled criterion and
    gradient: an identical call compiles nothing and returns the same design,
    and so does one from another starting design, since the design is an
    argument of the program. (The upper time bound is not: every optimised
    experiment is integrated to it.)"""
    k = ["A_to_B.k"]
    kw = dict(params=decay_params, time_bounds=(0.1, 20.0))
    first = aquakin.optimize_experiment(decay_reactor, _exp([1.0]), k, **kw)
    xla_compiles.clear()
    again = aquakin.optimize_experiment(decay_reactor, _exp([1.0]), k, **kw)
    assert xla_compiles == []
    np.testing.assert_array_equal(again.experiments[0].t_obs, first.experiments[0].t_obs)
    assert again.value == first.value

    moved = aquakin.optimize_experiment(decay_reactor, _exp([2.0]), k, **kw)
    assert xla_compiles == []
    assert float(moved.experiments[0].t_obs[0]) == pytest.approx(1.0 / K, rel=1e-4)


def _criterion_of_design(res, criterion, free_ic=False):
    """The criterion of ``res``'s design from the closed form, with no solve.

    Each sample of ``A = A0 exp(-k t)`` at time ``t`` has sensitivities
    ``-t A0 exp(-k t)`` to ``k`` and, with the initial ``A`` estimated (in log
    space, as ``FreeICConfig`` fits it), ``A0 exp(-k t)`` to ``log A0``; the
    information is ``J^T J / sigma^2`` over every sample of every experiment."""
    rows = []
    for experiment in res.experiments:
        a0 = float(experiment.C0[0])
        t = np.asarray(experiment.t_obs, dtype=float)
        remaining = a0 * np.exp(-K * t)
        columns = [-t * remaining] + ([remaining] if free_ic else [])
        rows.append(np.stack(columns, axis=1) / SIGMA)
    jacobian = np.concatenate(rows)
    return aquakin.design_criterion(jacobian.T @ jacobian, criterion)


def test_designs_scored_together_equal_the_ones_scored_alone(ozone_demand_model):
    """Designs that differ in their sampling times are scored from one solve. The search
    compares those values with the ones that come with a gradient."""
    model = ozone_demand_model
    reactor = aquakin.BatchReactor(model, model.default_conditions())
    C0 = model.concentrations({"O3": 50.0, "D": 15.0, "M": 1000.0})
    experiment = Experiment(C0, np.linspace(60.0, 600.0, 4), sigma=1.0, observed_species=["O3"])
    setup = _FisherSetup(reactor, [experiment], ["fast.k1", "slow.k2"], t_end=[7200.0])
    layout = _DesignLayout(n_base=0, time_slices=((0, 4),), conc=((0, 0),))
    bounds = (0.0, 7200.0, jnp.array([20.0]), jnp.array([150.0]), 10.0)
    program = _design_program(setup, layout, "D", None, None).at(
        setup.p0[None, :], setup.tobs, setup.C0, *bounds
    )
    designs = np.append(np.random.default_rng(2).uniform(0.0, 0.2, (5, 4)), np.full((5, 1), 0.4), 1)
    together = np.asarray(program.values(designs))
    alone = [float(program(x)[0]) for x in designs]
    np.testing.assert_allclose(together, alone, rtol=1e-9)
    assert np.ptp(together) > 0.1


def test_changed_structure_compiles_a_new_program(decay_reactor, decay_params, xla_compiles):
    """The cached program is keyed on what it bakes in: a different criterion or
    estimated set compiles a new program instead of reusing the first one, and
    each result is the criterion of its own design (the closed form: the
    program is decay at the fixed rate ``K``). A changed reactor setting: the
    next test (apart, as the four compiles took over 30 s on a CI runner)."""
    k = ["A_to_B.k"]
    kw = dict(params=decay_params, time_bounds=(0.1, 20.0), min_spacing=0.5)
    start = _exp([1.0, 2.0, 3.0])
    aquakin.optimize_experiment(decay_reactor, start, k, **kw)
    for change in (dict(criterion="A"), dict(free_ic=FreeICConfig(["A"]))):
        xla_compiles.clear()
        res = aquakin.optimize_experiment(decay_reactor, start, k, **kw, **change)
        assert xla_compiles
        criterion = change.get("criterion", "D")
        expected = _criterion_of_design(res, criterion, free_ic="free_ic" in change)
        # rel 1e-5: a solve at the reactor's default rtol (1e-6) against the closed form.
        assert res.value == pytest.approx(expected, rel=1e-5)


def test_a_reactor_setting_changed_in_place_compiles_a_new_program(
    decay_reactor, decay_params, xla_compiles
):
    """A reactor attribute changed in place is re-read: a new program, whose
    result is the criterion of its own design."""
    k = ["A_to_B.k"]
    kw = dict(params=decay_params, time_bounds=(0.1, 20.0), min_spacing=0.5)
    start = _exp([1.0, 2.0, 3.0])
    aquakin.optimize_experiment(decay_reactor, start, k, **kw)
    decay_reactor.rtol = 1e-9
    xla_compiles.clear()
    res = aquakin.optimize_experiment(decay_reactor, start, k, **kw)
    assert xla_compiles
    assert res.value == pytest.approx(_criterion_of_design(res, "D"))


def test_optimize_validation(shared_decay_reactor, decay_params):
    k = ["A_to_B.k"]
    opt = aquakin.optimize_experiment
    with pytest.raises(ValueError, match="Nothing to optimise"):
        opt(shared_decay_reactor, _exp([1.0]), k, optimize_times=False)
    with pytest.raises(ValueError, match="at least one"):
        opt(shared_decay_reactor, [], k)
    with pytest.raises(ValueError, match="outside time_bounds"):
        opt(shared_decay_reactor, _exp([5.0]), k, time_bounds=(0.1, 2.0))
    with pytest.raises(ValueError, match="minimum spacing"):
        opt(shared_decay_reactor, _exp([1.0, 1.5]), k, min_spacing=1.0, time_bounds=(0.1, 5.0))
    with pytest.raises(ValueError, match="lo < hi"):
        opt(shared_decay_reactor, _exp([1.0]), k, time_bounds=(3.0, 1.0))
    with pytest.raises(ValueError, match="share one time_unit"):
        opt(shared_decay_reactor, [_exp([1.0]), _exp([1.0], time_unit="min")], k)
    with pytest.raises(ValueError, match="outside"):
        opt(shared_decay_reactor, _exp([1.0]), k, optimize_times=False, initial_bounds={"A": (2.0, 3.0)})
    with pytest.raises(KeyError, match="Unknown species"):
        opt(shared_decay_reactor, _exp([1.0]), k, initial_bounds={"Z": (1.0, 2.0)})
    with pytest.raises(ValueError, match="refers to experiment"):
        opt(shared_decay_reactor, _exp([1.0]), k, initial_bounds={(3, "A"): (1.0, 2.0)})
    with pytest.raises(ValueError, match="lo < hi"):
        opt(shared_decay_reactor, _exp([1.0]), k, initial_bounds={"A": (2.0, 1.0)})
    # One sample cannot separate k from A0: singular for every criterion. D (-inf)
    # and E (0) reach the two different sides of the starting-design check.
    with pytest.raises(ValueError, match="singular for criterion 'D'"):
        opt(shared_decay_reactor, _exp([1.0]), k, params=decay_params, free_ic=FreeICConfig(["A"]))
    with pytest.raises(ValueError, match="singular for criterion 'E'"):
        opt(shared_decay_reactor, _exp([1.0]), k, params=decay_params, free_ic=FreeICConfig(["A"]), criterion="E")
    with pytest.raises(ValueError, match="Unknown criterion"):
        opt(shared_decay_reactor, _exp([1.0]), k, criterion="Z")


def test_nothing_to_estimate(shared_decay_reactor):
    with pytest.raises(ValueError, match="Nothing to estimate"):
        aquakin.fisher_information(shared_decay_reactor, _exp([1.0]), [])


_TWO_CLOCKS_YAML = """
model: {{name: two_stage, version: "1.0", description: growth and decay, references: []}}
species:
  - {{name: S, units: g_COD/m3, default_concentration: 20.0}}
  - {{name: NH, units: g_N/m3, default_concentration: 6.0}}
  - {{name: X, units: g_COD/m3, default_concentration: 10.0}}
reactions:
  - name: growth
    rate: "mu * [S] / (K_S + [S]) * [X]"
    parameters: {{mu: {{value: {mu!r}, units: 1/{unit}}}, K_S: {{value: 8.0, units: g_COD/m3}}}}
    stoichiometry: {{S: "-1 / 0.6", NH: -0.08, X: 1}}
  - name: decay
    rate: "b * [X]"
    parameters: {{b: {{value: {b!r}, units: 1/{unit}}}}}
    stoichiometry: {{X: -1, NH: 0.05}}
"""


@pytest.fixture(scope="module")
def two_clocks(tmp_path_factory):
    """``[(time units per day, reactor), ...]``: the growth and decay model with
    its rates per day and per hour, each compiled once for both starts."""
    folder = tmp_path_factory.mktemp("two_clocks")
    clocks = []
    for unit, per_day in (("d", 1.0), ("h", 24.0)):
        path = folder / f"{unit}.yaml"
        path.write_text(_TWO_CLOCKS_YAML.format(mu=1.164 / per_day, b=0.4 / per_day, unit=unit))
        model = aquakin.load_model_from_file(path)
        clocks.append((per_day, aquakin.BatchReactor(model, model.default_conditions())))
    return clocks


@pytest.mark.parametrize("start", [(0.3, 0.9), (0.5, 1.0)])
def test_a_d_optimal_design_does_not_depend_on_the_models_time_unit(two_clocks, start):
    """One model with its rates per day and per hour. The unit adds a constant to
    log det F, and the problem has two local optima: the search divided by its
    starting value, constant included, ended in the poorer one per day only."""
    times, values = [], []
    for per_day, reactor in two_clocks:
        experiment = Experiment(
            jnp.array([30.0, 5.0, 12.0]), np.array(start) * per_day,
            sigma=np.array([0.4, 0.08]), observed_species=["S", "NH"],
        )  # fmt: skip
        best = aquakin.optimize_experiment(
            reactor, experiment, ["growth.mu", "decay.b"], min_spacing=0.1 * per_day,
            time_bounds=(0.05 * per_day, 2.0 * per_day),
        )  # fmt: skip
        assert best.success
        times.append(np.asarray(best.experiments[0].t_obs) / per_day)
        # Each rate is 24 times smaller per hour, which adds 2 log 24 for each.
        values.append(best.value - 4.0 * np.log(per_day))
    np.testing.assert_allclose(times[0], times[1], rtol=1e-3)
    assert values[0] == pytest.approx(values[1], abs=1e-5)
    assert values[0] > 13.7  # the poorer optimum is at 13.65


# ---------- sampling times stay in order whatever the search proposes ----------


@pytest.mark.parametrize("n", [1, 2, 6])
def test_any_gaps_give_times_in_order_in_the_window(n):
    """Random proposals, most of them negative somewhere or longer than the window
    in all: SLSQP's inexact steps send such points, which used to reach the solve."""
    span, gap = 40.0, 3.0
    rng = np.random.default_rng(5)
    for x in rng.normal(0.1, 0.4, (200, n)):
        t = np.asarray(_times_from_gaps(jnp.asarray(x), span, gap))
        assert t[0] >= 0.0 and t[-1] <= span
        assert np.all(np.diff(t) >= gap * (1 - 1e-12))


def test_the_gradient_of_the_times_at_the_edges_of_the_window():
    """Samples at the minimum spacing have a gap of exactly 0, and one at the end
    uses the whole window: there each time still moves one for one with the gaps
    before it. (The derivative of a plain ``maximum(x, 0)`` is a half at 0.)"""
    span, gap = 40.0, 3.0
    lower = span * np.tril(np.ones((3, 3)))
    jacobian = jax.jacfwd(_times_from_gaps)
    for x in ([0.2, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.0, 1.0 - 2 * gap / span - 0.5]):
        np.testing.assert_allclose(jacobian(jnp.asarray(x), span, gap), lower, rtol=1e-14)


@pytest.mark.parametrize(
    ("window", "start", "spacing", "criterion", "least", "max_iter"),
    [
        ((1.0, 1800.0), (5.0, 900.0, 8), 5.0, "D", 12.88, 100),
        ((0.0, 7200.0), (60.0, 600.0, 6), 10.0, "D", 12.69, 100),
        ((1.0, 86400.0), (600.0, 7200.0, 8), 60.0, "D", 12.83, 100),
        ((1.0, 1800.0), (5.0, 900.0, 8), 5.0, "E", 28.2, 400),
    ],
)
def test_a_design_with_a_wide_window_converges(
    ozone_demand_model, window, start, spacing, criterion, least, max_iter
):
    """Early samples carry the information about the fast reaction, so the search has
    long steps to take; several of these sent times out of order or stopped before
    the optimum. For D, ``least`` is just under the best value found by any of the ways
    of posing the search that were tried; for E, whose criterion is not smooth, it is
    what a search over the times themselves reached. It is a floor, not
    the value to expect: rounding chooses which of E's local optima a search ends at
    (35.2, 43.5 or 47.3 here), so two JAX versions can end at different designs. The
    way to one of them can take just over the default 100 iterations."""
    model = ozone_demand_model
    reactor = aquakin.BatchReactor(model, model.default_conditions())
    C0 = model.concentrations({"O3": 50.0, "D": 15.0, "M": 1000.0})
    experiment = Experiment(C0, np.linspace(*start), sigma=1.0, observed_species=["O3"])
    best = aquakin.optimize_experiment(
        reactor, experiment, ["fast.k1", "slow.k2"], criterion=criterion, time_bounds=window,
        min_spacing=spacing,
        initial_bounds={"O3": (20.0, 150.0)}, max_iter=max_iter,
    )  # fmt: skip
    assert best.success, best.message
    assert best.value > least
    times = np.asarray(best.experiments[0].t_obs)
    assert np.all(np.diff(times) >= spacing - 1e-6)
    assert times[0] >= window[0] and times[-1] <= window[1]


def _wide_window_design(model, times, ozone=50.0, criterion="D", max_iter=100):
    """The six-sample case of the test above from other ``times``."""
    reactor = aquakin.BatchReactor(model, model.default_conditions())
    C0 = model.concentrations({"O3": ozone, "D": 15.0, "M": 1000.0})
    return aquakin.optimize_experiment(
        reactor, Experiment(C0, times, sigma=1.0, observed_species=["O3"]),
        ["fast.k1", "slow.k2"], criterion=criterion, time_bounds=(0.0, 7200.0),
        min_spacing=10.0, initial_bounds={"O3": (20.0, 150.0)}, max_iter=max_iter,
    )  # fmt: skip


def test_a_sample_that_tells_nothing_is_moved(ozone_demand_model):
    """The state at time 0 does not depend on the rates, and a small step away from it
    costs more than it tells, so a search that lands there (value 7.27) stops. Started
    there, it always did."""
    trapped = np.array([0.0, 10.0, 484.86, 494.86, 504.86, 514.86])
    best = _wide_window_design(ozone_demand_model, trapped, ozone=36.2)
    assert best.initial_value == pytest.approx(7.268, abs=0.001)
    assert best.success, best.message
    assert best.value > 12.69


@pytest.mark.parametrize("seed", range(4))
def test_rounding_does_not_choose_the_design(ozone_demand_model, seed):
    """A start changed by one part in 10^13, as another processor's rounding would. About
    a quarter of such starts ended in the poor design above."""
    change = 1e-13 * np.random.default_rng(seed).uniform(-1.0, 1.0, 6)
    best = _wide_window_design(ozone_demand_model, np.linspace(60.0, 600.0, 6) * (1.0 + change))
    assert best.success, best.message
    assert best.value > 12.69


@pytest.mark.parametrize(
    ("criterion", "reached"), [("A", 0.0349), ("modified_E", 1.001), ("E", 25.7), ("D", 13.03)]
)
def test_a_start_after_the_reaction_gives_a_good_design(ozone_demand_model, criterion, reached):
    """All samples at the end of the window, where the ozone is gone. The criterion
    changes by many powers of ten on the way from there; a search and a threshold at the
    scale of the start stopped at an A of 0.71 and a modified E of 1064, with success.
    Rounding chooses the way E's search takes to one of its local optima (28.1 or 31.2
    here), and it can take over the default 100 iterations: 219 was the most seen."""
    late = 7200.0 - 10.0 * np.arange(8)[::-1]
    max_iter = 400 if criterion == "E" else 100
    best = _wide_window_design(ozone_demand_model, late, criterion=criterion, max_iter=max_iter)
    assert best.success, best.message
    if criterion in ("A", "modified_E"):  # smaller is better
        assert best.value < reached
    else:
        assert best.value > reached


def test_moved_samples_keep_to_the_window_and_the_spacing():
    """Every sample of a design without runs is moved, and only the ends of a run at
    the minimum spacing; a design whose times are fixed has nothing to move."""
    window = _DesignWindow(ib={}, time_bounds=(5.0, 45.0), lo=5.0, span=40.0, gap=3.0, t_end=45.0)
    layout = _DesignLayout(n_base=0, time_slices=((0, 4),), conc=())
    for t, movable in (([0.0, 10.0, 20.0, 40.0], 4), ([1.0, 4.0, 7.0, 10.0], 2)):
        x = np.append(_gaps_from_times(np.array(t), 40.0, 3.0), 0.7)
        moves = list(_moved_samples(x, layout, window))
        assert len(moves) == movable * (_HALVINGS + 1)
        for design in moves:
            assert design[-1] == 0.7
            times = np.asarray(_times_from_gaps(jnp.asarray(design[:4]), 40.0, 3.0))
            assert times[0] >= 0.0 and times[-1] <= 40.0
            assert np.all(np.diff(times) >= 3.0 - 1e-9)
    fixed = _DesignLayout(n_base=0, time_slices=(), conc=((0, 0),))
    assert list(_moved_samples(np.array([0.5]), fixed, window)) == []


def test_a_search_that_ends_worse_than_its_start_keeps_the_start(monkeypatch):
    """One sample, best a quarter into the window. The first search stops at its half;
    the one from the moved sample ends at the far end, which is worse than its start."""
    ends = iter([0.5, 1.0])

    program = _DesignProgram(
        lambda designs: -((designs[:, 0] - 0.25) ** 2),
        lambda x: (-((x[0] - 0.25) ** 2), np.array([-2.0 * (x[0] - 0.25)])),
    )

    def search(objective, x0, **options):
        x = np.array([next(ends)])
        return OptimizeResult(x=x, fun=objective(x)[0], success=True)

    monkeypatch.setattr("aquakin.integrate.experiment_design.minimize", search)
    window = _DesignWindow(ib={}, time_bounds=(0.0, 8.0), lo=0.0, span=8.0, gap=1.0, t_end=8.0)
    layout = _DesignLayout(n_base=0, time_slices=((0, 1),), conc=())
    x, _res = _slsqp_design(program, np.array([0.6]), True, -1.0, layout, window, 9, 1e-9)
    assert x == pytest.approx([0.25])


def test_a_design_study_with_a_wide_window_runs(tmp_path):
    """The study that stopped with "saveat.ts must be increasing or decreasing"."""
    (tmp_path / "models").mkdir()
    shutil.copy(EXAMPLES / "ozone_demand.yaml", tmp_path / "models")
    create_study(
        tmp_path, "wide",
        {
            "kind": "design",
            "reactor": {"model": "models/ozone_demand.yaml", "conditions": {"T": 293.15}},
            "experiments": [
                {"initial": {"O3": 50.0, "D": 15.0, "M": 1000.0}, "t_obs": np.linspace(60, 600, 6).tolist()}
            ],
            "observed": ["O3"], "free": ["fast.k1", "slow.k2"], "sigma": 1.0, "criterion": "D",
            "time_bounds": [0, 7200], "min_spacing": 10, "initial_bounds": {"O3": [20, 150]},
        },
    )  # fmt: skip
    folder = tmp_path / "studies" / "wide"
    status = run_study(folder)
    assert status.state == "fresh", status
    times = yaml.safe_load((folder / "results" / "design.yaml").read_text())["experiments"][0]["t_obs"]
    assert np.all(np.diff(times) >= 10 - 1e-6)
