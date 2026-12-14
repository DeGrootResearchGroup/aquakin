"""Integration tests for :func:`aquakin.identifiability`.

The catalysed decay ``A -> B`` on a constant catalyst ``X`` gives
``A(t) = A0 exp(-k [X]0 t)``: only the product ``k [X]0`` is identifiable, so in
log coordinates the Fisher information has an exact null direction
``(log k - log [X]0) / sqrt(2)``.
"""

import dataclasses
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import Experiment, FreeICConfig, LaplaceConfig

FIXTURES = Path(__file__).parent.parent / "fixtures"
T_OBS = jnp.linspace(0.5, 12.0, 25)
LOG = {"A_to_B.k": "positive_log"}


@pytest.fixture(scope="module")
def catalysed_fim():
    model = aquakin.load_model_from_file(FIXTURES / "catalysed_decay.yaml")
    reactor = aquakin.BatchReactor(model, aquakin.SpatialConditions.uniform(1, T=293.15))
    design = Experiment(jnp.asarray([1.5, 0.0, 2.0]), T_OBS, sigma=0.01, observed_species=["A"])
    return aquakin.fisher_information(
        reactor, design, ["A_to_B.k"], transforms=LOG, free_ic=FreeICConfig(["A", "X"])
    )


@pytest.fixture(scope="module")
def decay_fim(simple_model):
    """Fisher information of first-order decay; built once, read-only."""
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    design = Experiment(jnp.asarray([1.5, 0.0]), T_OBS, sigma=0.01, observed_species=["A"])
    return aquakin.fisher_information(
        reactor,
        design,
        ["A_to_B.k"],
        params=simple_model.default_parameters().at[0].set(0.25),
        transforms=LOG,
        free_ic=FreeICConfig(["A"]),
    )


def test_structural_product_is_flagged(catalysed_fim):
    rep = aquakin.identifiability(catalysed_fim)
    assert rep.names == ["A_to_B.k", "ic[0].A", "ic[0].X"]

    (null,) = rep.unidentifiable
    assert null.relative_eigenvalue < 1e-10
    assert rep.directions[0] is null  # least identifiable first
    s = 2**-0.5
    assert null.loadings["A_to_B.k"] == pytest.approx(s, abs=1e-6)
    assert null.loadings["ic[0].X"] == pytest.approx(-s, abs=1e-6)
    assert null.loadings["ic[0].A"] == pytest.approx(0.0, abs=1e-6)
    assert list(null.loadings)[2] == "ic[0].A"  # ordered by magnitude

    # The sign convention is deterministic under the exact +/- tie: the first
    # name with a non-negligible loading is positive, even if V's sign flips.
    flipped = aquakin.identifiability(catalysed_fim.matrix[::-1, ::-1], names=rep.names[::-1])
    assert flipped.unidentifiable[0].loadings["ic[0].X"] == pytest.approx(s, abs=1e-6)

    i, j = rep.names.index("A_to_B.k"), rep.names.index("ic[0].X")
    assert rep.correlation[i, j] == pytest.approx(-1.0, abs=1e-6)
    np.testing.assert_allclose(np.diag(rep.correlation), 1.0)

    assert rep.std["A_to_B.k"] == np.inf and rep.std["ic[0].X"] == np.inf
    assert np.isfinite(rep.std["ic[0].A"])
    assert rep.relative_std["ic[0].A"] == pytest.approx(rep.std["ic[0].A"] / 1.5)

    assert rep.collinearity_index(["A_to_B.k", "ic[0].X"]) > 1e6
    best = rep.largest_identifiable_subset()
    assert len(best) == 2 and "ic[0].A" in best
    assert {"A_to_B.k", "ic[0].X"} not in [set(sub) for sub, _ in rep.identifiable_subsets()]


def test_well_posed_design_matches_cramer_rao(decay_fim):
    rep = aquakin.identifiability(decay_fim)
    assert rep.unidentifiable == []
    assert all(d.identifiable for d in rep.directions)
    for name, sd in decay_fim.std().items():
        assert rep.std[name] == pytest.approx(sd, rel=1e-8)

    cov = np.linalg.inv(decay_fim.matrix)
    rho = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
    assert rep.correlation[0, 1] == pytest.approx(rho, rel=1e-6)

    # For two quantities the normalised information has off-diagonal c and
    # smallest eigenvalue 1 - |c| (and |c| = |rho| for a 2x2 inverse).
    F = decay_fim.matrix
    c = F[0, 1] / np.sqrt(F[0, 0] * F[1, 1])
    gamma = (1.0 - abs(c)) ** -0.5
    assert rep.collinearity_index(rep.names) == pytest.approx(gamma, rel=1e-8)
    assert rep.collinearity_index(["A_to_B.k"]) == pytest.approx(1.0)
    assert rep.collinearity_table() == [(tuple(rep.names), pytest.approx(gamma, rel=1e-8))]
    assert rep.largest_identifiable_subset(threshold=gamma * 1.01) == tuple(rep.names)
    assert len(rep.largest_identifiable_subset(threshold=gamma * 0.99)) == 1


def test_eig_keep_controls_flagging(decay_fim):
    rep = aquakin.identifiability(decay_fim)
    w_rel = rep.directions[0].relative_eigenvalue
    flagged = aquakin.identifiability(decay_fim, eig_keep=min(0.99, 2 * w_rel))
    assert len(flagged.unidentifiable) == 1
    assert np.all(np.isfinite(list(flagged.std.values())))  # flagged, not singular


def test_from_calibration_result(decay_fit):
    joint, _ = decay_fit(LaplaceConfig(method="gauss_newton", include_ic=True, ridge=1e-12))
    rep = aquakin.identifiability(joint)
    assert rep.names == joint.joint_names
    np.testing.assert_allclose(rep.matrix, np.asarray(joint.joint_hessian))
    assert rep.std["ic[0].A"] == pytest.approx(
        np.sqrt(np.linalg.inv(rep.matrix)[1, 1]) * joint.ic_named[0]["A"], rel=1e-6
    )

    # The rate-only and laplace=False results differ from the joint one only in
    # the posterior fields identifiability reads, so they are built from the
    # joint fit rather than by two more fits.
    rate_only = dataclasses.replace(joint, joint_hessian=None, joint_names=None, joint_cov=None)
    assert aquakin.identifiability(rate_only).names == ["A_to_B.k"]

    no_laplace = dataclasses.replace(rate_only, hessian_unconstrained=None, posterior_cov=None)
    with pytest.raises(ValueError, match="laplace=True"):
        aquakin.identifiability(no_laplace)


def test_bare_matrix_and_zero_information():
    F = np.diag([4.0, 1.0, 0.0])
    rep = aquakin.identifiability(F, names=["a", "b", "c"])
    assert rep.std is None and rep.relative_std is None
    assert rep.collinearity_index(["a", "c"]) == np.inf
    assert len(rep.collinearity_table()) == 2**3 - 3 - 1
    assert len(rep.collinearity_table(max_size=2)) == 3
    assert rep.largest_identifiable_subset() == ("a", "b")
    assert ("c",) not in [s for s, _ in rep.identifiable_subsets()]

    rep = aquakin.identifiability(
        np.diag([4.0, 1.0]), names=["a", "b"], values={"a": 2.0, "b": 0.5}
    )
    assert rep.std == pytest.approx({"a": 0.5, "b": 1.0})
    assert rep.relative_std == pytest.approx({"a": 0.25, "b": 2.0})

    # A singular pair whose combination still has information gives inf for
    # the collinearity index, not an error.
    ones = aquakin.identifiability(np.ones((2, 2)), names=["a", "b"])
    assert ones.collinearity_index(["a", "b"]) == np.inf
    assert ones.largest_identifiable_subset() in [("a",), ("b",)]
    assert aquakin.identifiability(np.zeros((1, 1)) + 1.0, names=["a"]).collinearity_table() == []


def test_input_validation():
    with pytest.raises(ValueError, match="names="):
        aquakin.identifiability(np.eye(2))
    with pytest.raises(ValueError, match="does not match"):
        aquakin.identifiability(np.eye(2), names=["a"])
    with pytest.raises(ValueError, match="eig_keep"):
        aquakin.identifiability(np.eye(2), names=["a", "b"], eig_keep=1.0)
    with pytest.raises(ValueError, match="no positive eigenvalue"):
        aquakin.identifiability(np.zeros((2, 2)), names=["a", "b"])
    big = aquakin.identifiability(np.eye(21), names=[f"p{i}" for i in range(21)])
    with pytest.raises(ValueError, match="max_size"):
        big.collinearity_table()
    assert len(big.collinearity_table(max_size=2)) == 21 * 20 // 2


def test_round_off_loading_on_null_direction_is_ignored():
    """A zero-eigenvalue direction that is a alone plus a round-off-sized
    loading on b leaves b determined: finite std and no spurious correlation."""
    eps = 3e-3
    v0 = np.array([1.0, eps, 0.0]) / np.hypot(1.0, eps)
    v1 = np.array([-eps, 1.0, 0.0]) / np.hypot(1.0, eps)
    v2 = np.array([0.0, 0.0, 1.0])
    V = np.stack([v0, v1, v2], axis=1)
    F = V @ np.diag([0.0, 1.0, 4.0]) @ V.T
    values = {"a": 1.0, "b": 1.0, "c": 1.0}
    rep = aquakin.identifiability(F, names=["a", "b", "c"], values=values)
    assert rep.std["a"] == np.inf
    assert rep.std["b"] == pytest.approx(1.0, rel=1e-4)
    assert rep.std["c"] == pytest.approx(0.5)
    assert abs(rep.correlation[0, 1]) < 1e-3

    # A tolerance below the spurious loading counts b as involved.
    strict = aquakin.identifiability(F, names=["a", "b", "c"], values=values, null_loading_tol=1e-4)
    assert strict.std["b"] == np.inf
    with pytest.raises(ValueError, match="null_loading_tol"):
        aquakin.identifiability(F, names=["a", "b", "c"], null_loading_tol=0.0)


def test_at_bound_names_get_nan_std_and_others_are_conditional():
    """A quantity flagged at_bound gets a nan std; the others are the
    Cramer-Rao std with it held fixed (1/sqrt(F_aa) here), not the marginal."""
    F = np.array([[4.0, 1.5], [1.5, 1.0]])
    vals = {"a": 1.0, "b": 2.0}
    free = aquakin.identifiability(F, names=["a", "b"], values=vals)
    held = aquakin.identifiability(F, names=["a", "b"], values=vals, at_bound={"b": "lower"})
    assert held.at_bound == {"b": "lower"}
    assert np.isnan(held.std["b"]) and np.isnan(held.relative_std["b"])
    assert held.std["a"] == pytest.approx(1.0 / np.sqrt(4.0))
    assert free.std["a"] == pytest.approx(np.sqrt(np.linalg.inv(F)[0, 0]))
    assert free.at_bound == {}
    # The eigen-analysis still covers the whole matrix.
    np.testing.assert_allclose(held.eigenvalues, free.eigenvalues)
    with pytest.raises(ValueError, match="at_bound name"):
        aquakin.identifiability(F, names=["a", "b"], values=vals, at_bound={"c": "upper"})


def test_at_bound_held_fixed_with_uninformative_rest():
    """Holding the at-bound quantity fixed can leave the others with no
    information (an all-zero block) or with an exactly null direction of their
    own: those get an infinite std, the others a finite one, and the fixed one
    stays nan."""
    vals = {"a": 1.0, "b": 2.0, "c": 3.0}
    # Only "a" is informed; with "a" held, the {b, c} block is all zero.
    F = np.diag([4.0, 0.0, 0.0])
    rep = aquakin.identifiability(F, names=["a", "b", "c"], values=vals, at_bound={"a": "upper"})
    assert np.isnan(rep.std["a"])
    assert rep.std["b"] == np.inf and rep.std["c"] == np.inf
    # With "c" held, "a" is informed and "b" lies on a null direction.
    rep = aquakin.identifiability(F, names=["a", "b", "c"], values=vals, at_bound={"c": "lower"})
    assert np.isnan(rep.std["c"])
    assert rep.std["a"] == pytest.approx(0.5)
    assert rep.std["b"] == np.inf
    # Everything held: all nan.
    rep = aquakin.identifiability(
        F, names=["a", "b", "c"], values=vals, at_bound=dict.fromkeys(vals, "lower")
    )
    assert all(np.isnan(rep.std[n]) for n in vals)


def _info(J, names):
    """A FisherInformation from a hand-built noise-scaled Jacobian (unit values,
    no transforms), so a std is a covariance entry's square root."""
    J = np.asarray(J, dtype=float)
    return aquakin.FisherInformation(J.T @ J, names, ["none"] * len(names), dict.fromkeys(names, 1.0), J)


def test_full_bound_is_the_inverse_and_the_default_when_well_conditioned(decay_fim):
    """With no weak direction, bound="full" is inv(F) exactly, like the default,
    and reports the condition number of the unit-column Jacobian."""
    rng = np.random.default_rng(3)
    J = rng.normal(size=(30, 4)) * np.array([1.0, 1e3, 1e-3, 5.0])
    names = ["a", "b", "c", "d"]
    full = aquakin.identifiability(_info(J, names), bound="full")
    cond = aquakin.identifiability(_info(J, names))
    cov = np.linalg.inv(J.T @ J)
    np.testing.assert_allclose([full.std[n] for n in names], np.sqrt(np.diag(cov)), rtol=1e-10)
    np.testing.assert_allclose([cond.std[n] for n in names], np.sqrt(np.diag(cov)), rtol=1e-10)
    np.testing.assert_allclose(full.correlation, cond.correlation, rtol=1e-10, atol=1e-14)
    assert full.condition_number == pytest.approx(np.linalg.cond(J / np.linalg.norm(J, axis=0)), rel=1e-10)
    assert (full.bound, cond.bound, cond.condition_number) == ("full", "conditional", None)
    np.testing.assert_allclose(full.eigenvalues, cond.eigenvalues)

    # On a solved design, the full bound is FisherInformation.std().
    rep = aquakin.identifiability(decay_fim, bound="full")
    for name, sd in decay_fim.std().items():
        assert rep.std[name] == pytest.approx(sd, rel=1e-8)


def test_full_bound_decomposes_n_by_n_matrices_for_a_long_series(monkeypatch):
    """A Jacobian with a row per observation is reduced to its triangular
    factor first: no SVD sees the observations' rows, and the bound (with a
    weak direction and a held quantity) is the one from the whole Jacobian."""
    rng = np.random.default_rng(7)
    m, names = 4000, ["a", "b", "c", "d"]
    Z, _ = np.linalg.qr(rng.normal(size=(m, 4)))
    M = np.array([[1.0, 0.3, 0.0, 0.2], [0.0, 1.0, 0.5, 0.0], [0.4, 0.0, 1.0, 0.1], [0.0, 0.2, 0.0, 1.0]])
    J = Z @ np.diag([1.0, 2.0, 1e-5, 0.5]) @ M
    rows = []
    svd = np.linalg.svd

    def recording_svd(a, *args, **kwargs):
        rows.append(np.shape(a)[0])
        return svd(a, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "svd", recording_svd)
    full = aquakin.identifiability(_info(J, names), bound="full")
    held = aquakin.identifiability(_info(J, names), bound="full", at_bound={"d": "upper"})
    assert rows and max(rows) <= len(names)
    Minv = np.linalg.inv(M)
    cov = Minv @ np.diag([1.0, 0.25, 1e10, 4.0]) @ Minv.T
    np.testing.assert_allclose([full.std[n] for n in names], np.sqrt(np.diag(cov)), rtol=1e-6)
    cov_held = np.linalg.inv(J[:, :3].T @ J[:, :3])
    np.testing.assert_allclose([held.std[n] for n in names[:3]], np.sqrt(np.diag(cov_held)), rtol=1e-6)


def test_full_bound_keeps_a_weak_direction_and_ignores_reparameterization():
    """A resolved but weak direction (singular value 1e-6, information
    eigenvalue 1e-12) is below the conditional cut, so the default holds it
    known: a's std reads about 1 and b, c, d infinite. The full bound is the
    exact inverse, M^-1 diag(1, 1, 1e12, 1) M^-T for J = Z diag(1, 1, 1e-6, 1) M
    with Z orthonormal, and re-expressing b and d leaves a's std unchanged."""
    rng = np.random.default_rng(7)
    Z, _ = np.linalg.qr(rng.normal(size=(40, 4)))
    M = np.eye(4)
    M[0, 2], M[1, 2], M[3, 2], M[2, 3] = 1e-3, 0.5, -0.3, 0.2
    J = Z * np.array([1.0, 1.0, 1e-6, 1.0]) @ M
    names = ["a", "b", "c", "d"]
    Minv = np.linalg.inv(M)
    exact = np.sqrt(np.diag(Minv @ np.diag([1.0, 1.0, 1e12, 1.0]) @ Minv.T))

    full = aquakin.identifiability(_info(J, names), bound="full")
    # SVD of a unit-column matrix of condition ~1e6 loses about 1e6 eps.
    np.testing.assert_allclose([full.std[n] for n in names], exact, rtol=1e-8)
    assert full.condition_number > 1e6

    cond = aquakin.identifiability(_info(J, names))
    assert cond.std["a"] == pytest.approx(1.0, rel=1e-5)
    assert all(cond.std[n] == np.inf for n in "bcd")

    # theta'_b = theta_b + 2 theta_d, theta'_d = theta_d - 0.7 theta_c: a is untouched.
    R = np.eye(4)
    R[1, 3], R[3, 2] = 2.0, -0.7
    moved = aquakin.identifiability(_info(J @ np.linalg.inv(R), names), bound="full")
    assert moved.std["a"] == pytest.approx(exact[0], rel=1e-8)


def test_full_bound_exact_null_pair_and_at_bound():
    """Two identical columns are an exact null direction: both get an infinite
    std and a -1 correlation, the third keeps its own 1/|J_c|. Holding one of
    the pair at a bound drops its column, so the other gets 1/|J_a|; a column
    with no information left alone is infinite."""
    rng = np.random.default_rng(11)
    a, c = rng.normal(size=(2, 25))
    c = c - (c @ a) / (a @ a) * a  # orthogonal to a, so a's std is 1/|a| once b is fixed
    J = np.stack([a, a, c], axis=1)
    rep = aquakin.identifiability(_info(J, ["a", "b", "c"]), bound="full")
    assert rep.std["a"] == np.inf and rep.std["b"] == np.inf
    assert rep.std["c"] == pytest.approx(1.0 / np.linalg.norm(c), rel=1e-10)
    assert rep.correlation[0, 1] == pytest.approx(-1.0, abs=1e-8)

    held = aquakin.identifiability(_info(J, ["a", "b", "c"]), bound="full", at_bound={"b": "upper"})
    assert np.isnan(held.std["b"])
    assert held.std["a"] == pytest.approx(1.0 / np.linalg.norm(a), rel=1e-10)
    assert held.std["c"] == pytest.approx(1.0 / np.linalg.norm(c), rel=1e-10)

    # Only "a" informed: with it held, the rest has no information at all.
    J = np.stack([a, np.zeros(25), np.zeros(25)], axis=1)
    rep = aquakin.identifiability(_info(J, ["a", "b", "c"]), bound="full", at_bound={"a": "lower"})
    assert np.isnan(rep.std["a"]) and rep.std["b"] == np.inf and rep.std["c"] == np.inf
    # Everything held: all nan.
    rep = aquakin.identifiability(
        _info(J, ["a", "b", "c"]), bound="full", at_bound=dict.fromkeys("abc", "lower")
    )
    assert all(np.isnan(rep.std[n]) for n in "abc")


def test_full_bound_needs_a_jacobian(decay_fit):
    F = np.diag([4.0, 1.0])
    with pytest.raises(ValueError, match="bound must be 'conditional' or 'full'"):
        aquakin.identifiability(F, names=["a", "b"], bound="exact")
    with pytest.raises(ValueError, match=r"carries \(from fisher_information"):
        aquakin.identifiability(F, names=["a", "b"], bound="full")
    joint, _ = decay_fit(LaplaceConfig(method="gauss_newton", include_ic=True, ridge=1e-12))
    with pytest.raises(ValueError, match="a CalibrationResult or a bare matrix"):
        aquakin.identifiability(joint, bound="full")
    # As the message advises, a FisherInformation carrying the Jacobian works.
    J = np.diag([2.0, 1.0])
    rep = aquakin.identifiability(_info(J, ["a", "b"]), bound="full")
    assert rep.std == pytest.approx({"a": 0.5, "b": 1.0}, rel=1e-12)
