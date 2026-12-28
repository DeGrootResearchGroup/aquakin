"""Unit tests for :func:`aquakin.design_from_candidates`.

The relaxed method is checked against the classical D-optimal designs for
polynomial regression on [-1, 1]; the integer methods against brute force on
small pools; and the constraints, subset scoring, regularization and robust
(parameter-draw) design directly.
"""

import itertools

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import design_criterion, design_from_candidates

X = np.linspace(-1.0, 1.0, 21)


def _poly(degree):
    """Rank-one information of one observation of a polynomial at each x."""
    f = np.stack([X**k for k in range(degree + 1)], axis=1)
    return np.einsum("ci,cj->cij", f, f)


def _random_pool(seed, n_c=10, p=3, rank=2):
    g = np.random.default_rng(seed).normal(size=(n_c, rank, p))
    return np.einsum("cki,ckj->cij", g, g)


def _brute_force(F, k, base, criterion="D"):
    sign = 1.0 if criterion in ("D", "E") else -1.0
    return max(
        sign * design_criterion(base + F[list(c)].sum(axis=0), criterion)
        for c in itertools.combinations(range(len(F)), k)
    )


def test_relaxed_straight_line_puts_half_at_each_end():
    r = design_from_candidates(_poly(1), budget=1.0, max_repeats=None, method="relaxed")
    expected = np.zeros(len(X))
    expected[[0, -1]] = 0.5
    np.testing.assert_allclose(r.relaxed_weights, expected, atol=1e-6)
    max_var, q = r.equivalence
    assert q == 2.0
    assert max_var == pytest.approx(2.0, rel=1e-6)
    assert r.gap < 1e-8
    # The relaxed optimum's information is diag(1, 1): log det 0.
    assert r.relaxed_value == pytest.approx(0.0, abs=1e-8)


def test_relaxed_quadratic_puts_a_third_at_ends_and_centre():
    r = design_from_candidates(_poly(2), budget=1.0, max_repeats=None, method="relaxed")
    expected = np.zeros(len(X))
    expected[[0, 10, -1]] = 1.0 / 3.0
    np.testing.assert_allclose(r.relaxed_weights, expected, atol=1e-5)
    assert r.equivalence[0] == pytest.approx(3.0, rel=1e-5)
    assert r.equivalence[1] == 3.0


def test_integer_design_replicates_the_relaxed_support():
    """With replicates allowed, 4 straight-line samples go 2 + 2 to the ends,
    and the relaxed optimum is then attained (efficiency 1)."""
    r = design_from_candidates(_poly(1), budget=4, max_repeats=None)
    assert r.counts[0] == 2 and r.counts[-1] == 2 and r.counts.sum() == 4
    assert r.selected == [0, 20]
    assert r.value == pytest.approx(np.log(16.0))
    assert r.bound == pytest.approx(np.log(16.0), abs=1e-7)
    assert r.efficiency == pytest.approx(1.0, abs=1e-7)


@pytest.mark.parametrize("seed", [0, 1, 4, 5])
@pytest.mark.parametrize("criterion", ["D", "A"])
def test_exchange_and_auto_match_brute_force(seed, criterion):
    F, base = _random_pool(seed), 0.1 * np.eye(3)
    best = _brute_force(F, 3, base, criterion)
    sign = 1.0 if criterion == "D" else -1.0
    for method in ("exchange", "auto"):
        r = design_from_candidates(F, budget=3, base=base, criterion=criterion, method=method)
        assert sign * r.value == pytest.approx(best, rel=1e-10)
        assert r.counts.sum() == 3 and r.counts.max() == 1
    # The relaxed bound holds for every integer design.
    r = design_from_candidates(F, budget=3, base=base, criterion=criterion)
    assert sign * r.bound >= best - 1e-9
    assert 0.0 < r.efficiency <= 1.0


def test_auto_is_exact_on_small_pools():
    """Exhaustive scoring makes auto exact where exchange stops at a local
    optimum (this pool has one for D)."""
    F, base = _random_pool(16), 0.1 * np.eye(3)
    best = _brute_force(F, 3, base)
    ex = design_from_candidates(F, budget=3, base=base, method="exchange")
    auto = design_from_candidates(F, budget=3, base=base)
    assert ex.value < best - 1e-6
    assert auto.value == pytest.approx(best, rel=1e-12)
    assert auto.method == "exhaustive"
    # Without enumeration, auto still does at least as well as exchange.
    capped = design_from_candidates(F, budget=3, base=base, exhaustive_limit=0)
    assert capped.method != "exhaustive"
    assert capped.value >= ex.value - 1e-12


@pytest.mark.parametrize("seed", range(6))
def test_greedy_is_within_one_minus_one_over_e(seed):
    """With a positive-definite base, log det gain is monotone submodular, so
    greedy gets at least (1 - 1/e) of the best subset's gain."""
    F, base = _random_pool(seed), 0.1 * np.eye(3)
    best = _brute_force(F, 3, base)
    base_value = design_criterion(base, "D")
    g = design_from_candidates(F, budget=3, base=base, method="greedy")
    assert g.method == "greedy"
    assert g.value - base_value >= (1.0 - np.exp(-1.0)) * (best - base_value) - 1e-12
    ex = design_from_candidates(F, budget=3, base=base, method="exchange")
    assert ex.value >= g.value - 1e-12


def test_ties_break_by_index_and_results_are_deterministic():
    F = np.stack([np.eye(2)] * 5)
    r = design_from_candidates(F, budget=2, method="greedy")
    assert r.selected == [0, 1]
    again = design_from_candidates(F, budget=2, method="greedy")
    np.testing.assert_array_equal(r.counts, again.counts)


def test_costs_required_and_max_repeats_are_honoured():
    F = _poly(1)
    costs = np.ones(len(X))
    costs[0] = 3.0  # the left end is expensive
    r = design_from_candidates(F, budget=4, costs=costs, max_repeats=2, method="exchange")
    assert r.cost <= 4.0 + 1e-12
    assert r.counts.max() <= 2
    # Required candidates are always in the design, even uninformative ones.
    r = design_from_candidates(F, budget=3, required=[10])
    assert r.counts[10] >= 1 and r.counts.sum() == 3
    # Per-candidate caps.
    caps = np.ones(len(X), dtype=int)
    caps[-1] = 3
    r = design_from_candidates(F, budget=6, max_repeats=caps)
    assert r.counts[-1] <= 3 and np.all(r.counts[:-1] <= 1)
    assert r.counts.sum() == 6


def test_infeasible_budgets_raise():
    F = _poly(1)
    with pytest.raises(ValueError, match="required candidates cost"):
        design_from_candidates(F, budget=1, required=[0, 1])
    with pytest.raises(ValueError, match="buys no candidate"):
        design_from_candidates(F, budget=0.5)
    with pytest.raises(ValueError, match="positive"):
        design_from_candidates(F, budget=0.0)
    with pytest.raises(ValueError, match="costs"):
        design_from_candidates(F, budget=2, costs=np.zeros(len(X)))
    with pytest.raises(ValueError, match="max_repeats"):
        design_from_candidates(F, budget=2, max_repeats=0)
    with pytest.raises(KeyError, match="required"):
        design_from_candidates(F, budget=2, required=[99])


def test_subset_matches_schur_complement_of_design_criterion():
    F = _poly(2)
    names = ["a", "b", "c"]
    r = design_from_candidates(F, budget=5, names=names, subset=["b", "c"], max_repeats=None)
    M = np.einsum("c,cij->ij", r.counts, F)
    assert r.value == pytest.approx(design_criterion(M, "D", subset=["b", "c"], names=names))
    np.testing.assert_allclose(r.matrix, M)
    assert r.equivalence[1] == 2.0
    assert r.equivalence[0] == pytest.approx(2.0, rel=1e-5)
    with pytest.raises(ValueError, match="names"):
        design_from_candidates(F, budget=5, subset=["b"])


def test_singular_base_is_regularized_and_singular_pool_raises():
    """No base: early designs are singular, so selection uses a small ridge
    while the reported value is the plain criterion. A pool that cannot
    determine every parameter raises with guidance."""
    F = _random_pool(0, rank=1)
    best = _brute_force(F, 4, np.zeros((3, 3)))
    r = design_from_candidates(F, budget=4)
    assert r.regularized
    assert r.value == pytest.approx(best, rel=1e-6)
    for method in ("greedy", "exchange"):
        r = design_from_candidates(F, budget=4, method=method)
        assert np.isfinite(r.value)
    pos = design_from_candidates(F, budget=4, base=np.eye(3))
    assert not pos.regularized

    flat = F.copy()
    flat[:, 2, :] = flat[:, :, 2] = 0.0  # nothing informs the third parameter
    with pytest.raises(ValueError, match="cannot determine"):
        design_from_candidates(flat, budget=4)
    # ... but a prior on it is enough.
    r = design_from_candidates(flat, budget=4, base=np.diag([0.0, 0.0, 1.0]))
    assert np.isfinite(r.value)


def test_param_draws_average_the_criterion():
    """Identical draws reproduce the single design; the criterion is the mean
    over draws; the draw axis can be first or second."""
    F = _random_pool(2)
    base = 0.1 * np.eye(3)
    single = design_from_candidates(F, budget=3, base=base)
    stacked = design_from_candidates(np.stack([F, F]), budget=3, base=base, param_draws_axis=0)
    np.testing.assert_array_equal(stacked.counts, single.counts)
    assert stacked.value == pytest.approx(single.value)

    G = _random_pool(3)
    draws = np.stack([F, G])
    r = design_from_candidates(draws, budget=3, base=base, param_draws_axis=0)
    chosen = r.counts.astype(bool)
    mean = 0.5 * (
        design_criterion(base + F[chosen].sum(0), "D")
        + design_criterion(base + G[chosen].sum(0), "D")
    )
    assert r.value == pytest.approx(mean)
    assert r.matrix.shape == (3, 3)
    swapped = design_from_candidates(
        np.swapaxes(draws, 0, 1), budget=3, base=base, param_draws_axis=1
    )
    np.testing.assert_array_equal(swapped.counts, r.counts)


def test_gains_and_non_relaxable_criteria():
    F, base = _random_pool(1), 0.1 * np.eye(3)
    r = design_from_candidates(F, budget=3, base=base)
    after = [design_criterion(r.matrix + F[c], "D") - r.value for c in range(len(F))]
    np.testing.assert_allclose(r.gains, after, rtol=1e-10)
    for crit in ("E", "modified_E"):
        with pytest.raises(ValueError, match="relaxed"):
            design_from_candidates(F, budget=3, base=base, criterion=crit, method="relaxed")
        e = design_from_candidates(F, budget=3, base=base, criterion=crit)
        assert e.relaxed_weights is None and e.bound is None
    best_e = _brute_force(F, 3, base, "E")
    assert design_from_candidates(F, budget=3, base=base, criterion="E").value == pytest.approx(
        best_e
    )


def test_pool_from_fisher_information_from_fn_groups():
    """The groups returned by fisher_information_from_fn are a labelled pool;
    required candidates are given by label."""
    t = jnp.linspace(0.0, 4.0, 9)

    def fn(theta):
        a, k = theta
        return a * jnp.exp(-k * t)

    _, per_time = aquakin.fisher_information_from_fn(
        fn,
        jnp.array([2.0, 0.7]),
        names=["a", "k"],
        sigma=0.05,
        groups=[f"t{i}" for i in range(9)],
    )
    r = design_from_candidates(per_time, budget=3, required=["t8"])
    assert r.labels == [f"t{i}" for i in range(9)]
    assert "t8" in r.selected and len(r.selected) == 3
    # For exponential decay the information about k peaks at t = 1/k, so the
    # choice must include an early sample (for a) and one near 1/k.
    assert "t0" in r.selected
    with pytest.raises(KeyError, match="Unknown required candidate 't9'"):
        design_from_candidates(per_time, budget=3, required=["t9"])


def test_pool_and_option_validation():
    F = _poly(1)
    info = [
        aquakin.FisherInformation(
            matrix=m,
            names=["a", "b"],
            transforms=["none"] * 2,
            values={},
            jacobian=np.zeros((0, 2)),
        )
        for m in F
    ]
    # A list of FisherInformation is a pool labelled by index.
    r = design_from_candidates(info, budget=2)
    assert r.labels == list(range(len(X)))
    assert r.selected == [0, 20]
    with pytest.raises(ValueError, match="Unknown method"):
        design_from_candidates(F, budget=2, method="random")
    with pytest.raises(ValueError, match="FisherInformation objects"):
        design_from_candidates({"a": F[0]}, budget=1)
    with pytest.raises(ValueError, match="FisherInformation objects"):
        design_from_candidates({}, budget=1)
    renamed = info[:2] + [
        aquakin.FisherInformation(
            matrix=F[2],
            names=["a", "c"],
            transforms=["none"] * 2,
            values={},
            jacobian=np.zeros((0, 2)),
        )
    ]
    with pytest.raises(ValueError, match="same names"):
        design_from_candidates(renamed, budget=2)
    with pytest.raises(ValueError, match="disagrees"):
        design_from_candidates(info, budget=2, names=["x", "y"])
    with pytest.raises(ValueError, match="only to an array"):
        design_from_candidates(info, budget=2, param_draws_axis=0)
    with pytest.raises(ValueError, match="param_draws_axis="):
        design_from_candidates(np.stack([F, F]), budget=2)
    with pytest.raises(ValueError, match="4-D"):
        design_from_candidates(F, budget=2, param_draws_axis=0)
    with pytest.raises(ValueError, match="4-D"):
        design_from_candidates(np.stack([F, F]), budget=2, param_draws_axis=2)
    with pytest.raises(ValueError, match="square"):
        design_from_candidates(np.zeros((3, 2, 3)), budget=2)
    with pytest.raises(ValueError, match="names has"):
        design_from_candidates(F, budget=2, names=["a"])
    with pytest.raises(ValueError, match="base must be"):
        design_from_candidates(F, budget=2, base=np.eye(3))
    # A FisherInformation base, and a per-draw base.
    r = design_from_candidates(info, budget=2, base=info[10])
    assert r.regularized  # one rank-one sample is still singular
    assert np.isfinite(r.value)
    r = design_from_candidates(
        np.stack([F, F]), budget=2, base=np.stack([np.eye(2), 2 * np.eye(2)]), param_draws_axis=0
    )
    assert np.isfinite(r.value)


def test_relaxed_a_criterion_on_a_subset_and_iteration_cap():
    """A on a subset gives a lower bound on the trace; a solver stopped after
    one iteration still returns a feasible relaxed design and an honest gap."""
    F = _poly(2)
    names = ["a", "b", "c"]
    r = design_from_candidates(F, budget=3, names=names, subset=["b"], criterion="A")
    assert r.bound <= r.value + 1e-9
    assert 0.0 < r.efficiency <= 1.0
    assert r.equivalence is None
    capped = design_from_candidates(F, budget=3, method="relaxed", max_iter=1)
    assert capped.relaxed_weights.sum() == pytest.approx(3.0)
    assert capped.gap > 1e-6
    full = design_from_candidates(F, budget=3, method="relaxed")
    assert full.gap < capped.gap


def test_modified_e_greedy_stops_and_exchange_adds():
    """modified-E can get worse with more information, so once the design is
    non-singular greedy stops when nothing improves it. Before that it always
    adds, even though the ridge-only start already has condition number 1."""
    F = np.stack([np.diag([1.0, 1.0]), np.diag([4.0, 0.0]), np.diag([0.0, 0.5])])
    g = design_from_candidates(F, budget=3, criterion="modified_E", method="greedy")
    assert g.counts.tolist() == [1, 0, 0]
    assert g.value == pytest.approx(1.0)
    ex = design_from_candidates(F, budget=3, criterion="modified_E", method="exchange")
    assert ex.value <= g.value


def _brute_force_modified_e(F, budget):
    """The least condition number of any non-empty design of at most
    ``budget`` distinct candidates, and its counts."""
    designs = [
        np.array(n) for n in itertools.product([0, 1], repeat=len(F)) if 0 < sum(n) <= budget
    ]
    values = [design_criterion(np.einsum("c,cij->ij", n, F), "modified_E") for n in designs]
    k = int(np.argmin(values))
    return float(values[k]), designs[k]


def test_modified_e_without_a_base_is_the_exact_optimum_not_the_empty_design():
    """With no base, selection adds a ridge, on which the empty design has the
    least possible condition number (1) while determining nothing. Auto must
    still return the exact optimum over the designs that determine every
    parameter (#1481)."""
    rng = np.random.default_rng(0)
    F = np.array(
        [(lambda a: a.T @ a)(rng.standard_normal((2, 3)) * rng.uniform(0.3, 3)) for _ in range(7)]
    )
    best, counts = _brute_force_modified_e(F, 4)
    r = design_from_candidates(F, budget=4, criterion="modified_E")
    assert r.regularized and r.method == "exhaustive"
    assert r.value == pytest.approx(best, rel=1e-12)
    np.testing.assert_array_equal(r.counts, counts)


def test_modified_e_ranks_determined_designs_by_the_plain_criterion():
    """Two nearly parallel rank-one candidates determine the parameters with a
    smallest eigenvalue near the selection ridge, which then reorders the
    designs: the ridge ranks (0, 2) first, the plain condition number (0, 1),
    about 13 times smaller. Auto and exchange compare the plain criterion once
    a design is determined (#1481)."""
    eps = 3e-4
    F = np.stack([np.outer(v, v) for v in ([1.0, 0.0], [1.0, eps], [0.3, 0.15 * eps])])
    best, counts = _brute_force_modified_e(F, 2)
    assert counts.tolist() == [1, 1, 0]
    for method in ("auto", "exchange"):
        r = design_from_candidates(F, budget=2, criterion="modified_E", method=method)
        assert r.value == pytest.approx(best, rel=1e-12)
        assert r.counts.tolist() == [1, 1, 0]


def test_modified_e_with_no_determined_design_in_budget_spends_the_budget():
    """When no affordable design determines the parameters, auto does not
    return the enumerated empty design: it falls back to greedy and exchange,
    which add the best candidate while the design is singular."""
    F = _random_pool(0, n_c=5, rank=1)
    r = design_from_candidates(F, budget=2, criterion="modified_E")
    assert r.method == "exchange"
    assert r.counts.sum() == 2
    assert r.value == np.inf


def test_exchange_skips_removals_with_nothing_to_swap_in():
    """When every other candidate is at its cap, dropping one leaves nothing
    to add in its place, and exchange keeps the design."""
    F = np.stack([np.diag([1.0, 0.0]), np.diag([0.0, 1.0])])
    r = design_from_candidates(F, budget=2, method="exchange", base=0.1 * np.eye(2))
    assert r.counts.tolist() == [1, 1]


def test_internal_singular_and_projection_edges():
    """Edge cases of the relaxed solver's internals that a well-posed pool
    reaches only in a line search."""
    from aquakin.integrate.candidate_design import (
        _Context,
        _exchange,
        _greedy,
        _project,
        _solve_relaxed,
        _value_and_grad,
    )

    F = _poly(2)[None]
    zero = np.zeros((1, 3, 3))
    w = np.zeros(len(X))
    w[0] = 1.0  # a single rank-one sample: singular
    for crit, sub, nui in [
        ("D", None, None),
        ("D", np.array([0]), np.array([1, 2])),
        ("A", None, None),
    ]:
        f, g = _value_and_grad(w, F, zero, crit, sub, nui)
        assert f == -np.inf and g is None
    # An invertible but indefinite matrix (as a line search might reach).
    w[[10, 20]] = 1.0
    neg = zero.copy()
    neg[0, 0, 0] = -10.0
    assert _value_and_grad(w, F, neg, "D", None, None)[1] is None
    assert _value_and_grad(w, F, neg, "A", None, None)[1] is None
    neg_nn = zero.copy()
    neg_nn[0, 1, 1] = -10.0
    assert _value_and_grad(w, F, neg_nn, "D", np.array([0]), np.array([1, 2]))[1] is None
    nan = np.full((1, 3, 3), np.nan)
    with np.errstate(invalid="ignore"):
        assert _value_and_grad(w, F, nan, "D", None, None)[1] is None

    # Projection onto an uncapped budget from far below it.
    cost = np.ones(4)
    p = _project(np.array([-50.0, -60.0, -70.0, -80.0]), cost, 2.0, np.zeros(4), np.full(4, np.inf))
    assert p @ cost == pytest.approx(2.0) and np.all(p >= 0.0)

    lower, upper = np.zeros(len(X)), np.ones(len(X))
    with pytest.raises(ValueError, match="relaxed design is singular"):
        _solve_relaxed(
            np.zeros_like(F), zero, np.ones(len(X)), 2.0, lower, upper, "D", None, None, 1e-9, 10
        )

    ctx = _Context(3, np.ones(3), 2.0, np.zeros(3), np.ones(3), "D")
    # Greedy stops when no addition has a finite value.
    n = _greedy(np.zeros(3), ctx, lambda n: (lambda n: 0.0, lambda n: np.full(3, -np.inf)))
    assert n.tolist() == [0.0, 0.0, 0.0]
    # Exchange stops at its pass limit even while it is still improving.
    n = _exchange(
        np.zeros(3),
        ctx,
        lambda n: (lambda n: float(n.sum()), lambda n: n.sum() + 1.0 + np.zeros(3)),
        max_passes=1,
    )
    assert n.sum() == 1.0


@pytest.mark.parametrize("criterion", ["D", "A"])
@pytest.mark.parametrize("method", ["auto", "relaxed", "exchange"])
@pytest.mark.parametrize(
    "last", [[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, -1.0, 2.0]], ids=["unseen", "seen only as a sum"]
)
def test_a_subset_beside_a_nuisance_the_pool_does_not_determine(last, method, criterion):
    """``d`` is not seen by any candidate, or only as ``c + d``: the pool still
    determines ``a``, and candidates 1 and 2 cancel ``c`` best, leaving ``a`` with
    2^2 + 1^2 - (2 - 1)^2 / 2 = 4.5 (#2079)."""
    J = np.column_stack([[1.0, 2.0, 1.0, 0.0], [0.0, 1.0, -1.0, 2.0], last])
    F = np.einsum("ci,cj->cij", J, J)
    r = design_from_candidates(
        F, budget=2, names=["a", "c", "d"], subset=["a"], criterion=criterion, method=method
    )
    assert r.counts.tolist() == [0, 1, 1, 0]
    assert r.value == pytest.approx(np.log(4.5) if criterion == "D" else 1.0 / 4.5)


@pytest.mark.parametrize("criterion", ["D", "A"])
def test_the_relaxed_gradient_beside_an_undetermined_nuisance(criterion):
    """Against central differences of the criterion itself, over two draws of a
    pool that never sees the last quantity and sees two others only as a sum."""
    from aquakin.integrate.candidate_design import _value_and_grad

    J = np.random.default_rng(1).standard_normal((2, 6, 5))
    J[:, :, 3], J[:, :, 4] = J[:, :, 2], 0.0
    F = np.einsum("dci,dcj->dcij", J, J)
    w, names = np.arange(1.0, 7.0), list("abcde")
    sign = 1.0 if criterion == "D" else -1.0

    def value(w):
        M = np.einsum("c,dcij->dij", w, F)
        kw = dict(subset=["a", "b"], names=names)
        return sign * np.mean([design_criterion(m, criterion, **kw) for m in M])

    f, grad = _value_and_grad(
        w, F, np.zeros((2, 5, 5)), criterion, np.array([0, 1]), np.array([2, 3, 4])
    )
    assert f == pytest.approx(value(w), rel=1e-10)
    h = 1e-4
    slopes = [(value(w + h * e) - value(w - h * e)) / (2.0 * h) for e in np.eye(6)]
    np.testing.assert_allclose(grad, slopes, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("method", ["auto", "exchange", "greedy"])
@pytest.mark.parametrize("unit", [1.0, 3600.0, 1e6])
def test_the_design_does_not_depend_on_a_parameters_unit(unit, method):
    """Two samples of ``A0 exp(-k t)``, ``k`` untransformed in 1/h, 1/min, 1/s and
    smaller: a unit adds a constant to ``log det F``, so the pair is the best of all
    in every one (#2081: at 1/s "exhaustive" returned one with 0.30 of its efficiency)."""
    t = np.array([1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0])
    y = np.exp(-0.05 * t)
    J = np.stack([y, -t * y * unit], axis=1)  # A0 = 1, k per 1/unit h
    F = np.einsum("ci,cj->cij", J, J)
    pairs = list(itertools.combinations(range(len(t)), 2))
    best = max(pairs, key=lambda p: np.linalg.slogdet(F[list(p)].sum(axis=0) / unit)[1])
    res = design_from_candidates(F, budget=2, criterion="D", method=method, max_repeats=1)
    chosen = tuple(int(i) for i in np.flatnonzero(res.counts))
    if method == "greedy":  # adds the best second sample to the best first
        chosen_in_hours = design_from_candidates(
            F / np.outer([1.0, unit], [1.0, unit]), budget=2, method=method, max_repeats=1
        )
        np.testing.assert_array_equal(res.counts, chosen_in_hours.counts)
    else:
        assert chosen == best


@pytest.mark.parametrize("criterion", ["D", "A", "E", "modified_E"])
def test_exhaustive_is_the_best_design_when_the_information_differs_in_size(criterion):
    """Against listing every design, with parameters 1e4 apart in size and no
    information in hand."""
    rng = np.random.default_rng(3)
    for _ in range(3):
        J = rng.standard_normal((7, 2)) * [1.0, 1e4]
        F = np.einsum("ci,cj->cij", J, J)
        sign = -1.0 if criterion in ("A", "modified_E") else 1.0
        best = max(
            sign * design_criterion(F[list(c)].sum(axis=0), criterion)
            for c in itertools.combinations(range(7), 3)
        )
        res = design_from_candidates(F, budget=3, criterion=criterion, max_repeats=1)
        assert res.method == "exhaustive"
        if criterion == "modified_E":  # a design of two samples may be better still
            assert res.value <= -best * (1.0 + 1e-9)
        else:
            assert sign * res.value == pytest.approx(best, rel=1e-9)


def test_greedy_under_a_starts_from_what_the_designs_tell():
    """Until a design determines the parameters, the trace of the inverse on the
    ridge is ruled by the ridge: greedy under A then picked its first candidates by
    the direction still missing, and ended with as little as 0.004 of the best design's
    efficiency on such pools. Against listing every design of three samples."""
    rng = np.random.default_rng(7)
    efficiency = []
    for _ in range(6):
        J = rng.standard_normal((7, 3)) * 10.0 ** rng.uniform(-1.0, 1.0, (7, 1))
        F = np.einsum("ci,cj->cij", J, J)
        kw = dict(budget=3, criterion="A", max_repeats=1)
        best = design_from_candidates(F, **kw)
        assert best.method == "exhaustive"
        efficiency.append(best.value / design_from_candidates(F, method="greedy", **kw).value)
    assert np.mean(efficiency) > 0.9 and min(efficiency) > 0.75
