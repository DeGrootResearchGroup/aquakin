"""Integration tests for the forward (variational) sensitivity solver.

``reactor.solve_sensitivity`` integrates ``S = dC/dtheta`` alongside the state,
with adaptive control over both, so the sensitivity is exact and finite without
the ``dtmax`` cap that ordinary AD through a stiff solve needs. The fast tests
here check exactness against a closed-form sensitivity and against ``jax.jacfwd``
on small models; the slow ``validation``-marked tests check the headline claim
on a genuinely stiff model (the uncapped augmented solve matches a capped
``jacfwd``) and that the JVP flows through a state-derived-pH speciation solver.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.integrate.forward_sensitivity import sensitivity_request
from tests.helpers import SECONDS_PER_DAY

# This module mixes three tiers (see the per-test markers):
#   * fast gate     -- cheap correctness/equivalence checks on the toy decay
#                      and small UV/H2O2 models (analytic-decay exactness,
#                      the simultaneous-corrector vs dense-augmented Option-A/B
#                      equivalence, the multi-parameter jacfwd match,
#                      accessors, errors);
#   * ``slow``      -- the jacfwd-reference comparisons, which compile a second
#                      reactor plus a reference Jacobian per test (~2-3 s each);
#   * ``validation``-- the headline stiff-model claims (the uncapped augmented
#                      solve matches a capped jacfwd; the JVP flowing through a
#                      state-derived pH solver), tens of seconds each.
# So a PR that breaks forward-sensitivity correctness fails in the fast gate,
# not only at merge.


# --- Fast exactness / API tests -----------------------------------------


def test_analytic_decay_sensitivity_exact(simple_model):
    # First-order decay A -> B: A(t) = A0 e^{-kt}, so dA/dk = -t A0 e^{-kt} and
    # dB/dk = +t A0 e^{-kt} in closed form.
    cond = aquakin.SpatialConditions.uniform(T=293.15)
    reactor = aquakin.BatchReactor(simple_model, cond, settings=aquakin.SolverSettings(
        rtol=1e-11,
        atol=1e-13,
    ))
    C0 = jnp.asarray([1.0, 0.0])
    p = simple_model.default_parameters()
    k = float(p[0])
    t_eval = jnp.linspace(0.0, 20.0, 11)

    sol, S = reactor.solve_sensitivity(
        C0, (0.0, 20.0), t_eval, params=p, sens_params=["A_to_B.k"]
    )
    assert S.shape == (11, 2, 1)
    dA = -t_eval * jnp.exp(-k * t_eval)
    dB = t_eval * jnp.exp(-k * t_eval)
    assert float(jnp.max(jnp.abs(S[:, 0, 0] - dA))) < 1e-7
    assert float(jnp.max(jnp.abs(S[:, 1, 0] - dB))) < 1e-7
    # The primal state is the usual solution, uncapped.
    assert float(jnp.max(jnp.abs(sol.C_named("A") - jnp.exp(-k * t_eval)))) < 1e-6


def test_matches_jacfwd_multi_param():
    # On a small non-stiff model the augmented solve must reproduce jax.jacfwd
    # for several parameters at once.
    net = aquakin.load_model("uv_h2o2")
    cond = net.default_conditions(1)
    C0 = net.default_concentrations()
    p = net.default_parameters()
    names = list(net.parameters)
    t_eval = jnp.linspace(0.0, 5.0, 6)

    ref = aquakin.BatchReactor(
        net, cond,
        settings=aquakin.SolverSettings(
            diff=aquakin.DifferentiationConfig(mode="forward", method="through_solve"),
        ))

    def Cfn(pp):
        return ref.solve(C0, (0.0, 5.0), t_eval, params=pp).C

    J = jax.jacfwd(Cfn)(p)  # (n_t, n_species, n_params)

    r = aquakin.BatchReactor(net, cond)
    _, S = r.solve_sensitivity(C0, (0.0, 5.0), t_eval, params=p, sens_params=names)
    assert S.shape == J.shape
    assert float(jnp.max(jnp.abs(S - J))) < 1e-7


def test_int_indices_equivalent_to_names(simple_model):
    cond = aquakin.SpatialConditions.uniform(T=293.15)
    reactor = aquakin.BatchReactor(simple_model, cond)
    C0 = jnp.asarray([1.0, 0.0])
    p = simple_model.default_parameters()
    t_eval = jnp.linspace(0.0, 10.0, 6)
    _, S_name = reactor.solve_sensitivity(
        C0, (0.0, 10.0), t_eval, params=p, sens_params=["A_to_B.k"]
    )
    _, S_idx = reactor.solve_sensitivity(
        C0, (0.0, 10.0), t_eval, params=p, sens_params=[0]
    )
    assert jnp.allclose(S_name, S_idx)


def test_biofilm_sensitivity_matches_jacfwd(simple_model):
    cond = aquakin.SpatialConditions.uniform(T=293.15)
    kw = dict(
        n_layers=4, thickness=8e-4, area_per_volume=50.0,
        diffusivity=1e-4 * SECONDS_PER_DAY, boundary_layer=1e-4,
    )
    tol = dict(rtol=1e-9, atol=1e-11)
    n = simple_model.n_species
    C0 = jnp.zeros((5, n)).at[0, simple_model.species_index["A"]].set(1.0)
    p = simple_model.default_parameters()
    t_eval = jnp.linspace(0.0, 5.0, 6)

    ref = aquakin.BiofilmReactor(
        simple_model, cond,
        settings=aquakin.SolverSettings(
            **tol, diff=aquakin.DifferentiationConfig(mode="forward", method="through_solve"),
        ),
        **kw,
    )

    def bulkC(pp):
        return ref.solve(C0, (0.0, 5.0), t_eval, params=pp).C  # bulk trajectory

    J = jax.jacfwd(bulkC)(p)[:, :, 0]

    r = aquakin.BiofilmReactor(simple_model, cond, settings=aquakin.SolverSettings(**tol), **kw)
    sol, S = r.solve_sensitivity(
        C0, (0.0, 5.0), t_eval, params=p, sens_params=["A_to_B.k"]
    )
    assert S.shape == (6, n, 1)
    assert sol.profile.shape == (6, 5, n)
    assert float(jnp.max(jnp.abs(S[:, :, 0] - J))) < 1e-6


def test_pfr_sensitivity_matches_jacfwd(simple_model):
    cond = aquakin.SpatialConditions.uniform(T=293.15)
    C0 = jnp.asarray([1.0, 0.0])
    p = simple_model.default_parameters()

    ref = aquakin.PlugFlowReactor(
        simple_model, cond, n_points=6, length=10.0, velocity=1.0,
        settings=aquakin.SolverSettings(rtol=1e-10, atol=1e-12),
    )
    # The PFR uses the default (reverse-mode) adjoint, so the reference Jacobian
    # is taken with jacrev; the augmented forward solve must reproduce it.
    def Cfn(pp):
        return ref.solve(C0, params=pp).C

    J = jax.jacrev(Cfn)(p)[:, :, 0]
    _, S = ref.solve_sensitivity(C0, params=p, sens_params=["A_to_B.k"])
    assert S.shape == (6, 2, 1)
    assert float(jnp.max(jnp.abs(S[:, :, 0] - J))) < 1e-6


def test_free_function_and_accessors():
    net = aquakin.load_model("uv_h2o2")
    cond = net.default_conditions(1)
    C0 = net.default_concentrations()
    p = net.default_parameters()
    reactor = aquakin.BatchReactor(net, cond)
    names = list(net.parameters)
    t_eval = jnp.linspace(0.0, 5.0, 6)

    res = aquakin.forward_sensitivity(
        reactor, C0, params=p, sens_params=names, t_span=(0.0, 5.0), t_eval=t_eval
    )
    assert res.sens_params == names
    assert res.S.shape == (6, net.n_species, len(names))
    sp = net.species[0]
    assert res.S_named(sp).shape == (6, len(names))
    assert res.dC_dparam(sp, names[0]).shape == (6,)
    assert jnp.allclose(res.dC_dparam(sp, names[0]), res.S[:, 0, 0])
    # solution is the usual trajectory
    assert res.solution.C.shape == (6, net.n_species)


def test_sensitivity_atol_defaults_and_overrides():
    """``sensitivity_atol`` -- the tolerance on ``S`` that both correctors use:
    by default ``atol_y / |theta_j|``, floored, with the scale 1 for a parameter at
    exactly 0, which has no size of its own; ``param_scale`` replaces ``|theta_j|``; ``sens_atol``
    replaces the whole default, ``param_scale`` included."""
    from aquakin.integrate.forward_sensitivity import _SCALE_FLOOR, sensitivity_atol

    atol_y = jnp.array([1e-6, 1e-3])
    theta = jnp.array([2.0, -0.5, 0.0])
    tiny = jnp.array([1e-9, -1e-15, 0.0])

    def rows(per_param):  # (k,) -> (k, ndof): row j is atol_y / per_param[j]
        return np.asarray(atol_y)[None, :] / np.asarray(per_param, dtype=float)[:, None]

    np.testing.assert_allclose(sensitivity_atol(atol_y, theta), rows([2.0, 0.5, 1.0]))
    np.testing.assert_allclose(sensitivity_atol(atol_y, tiny), rows([1e-9, _SCALE_FLOOR, 1.0]))
    np.testing.assert_allclose(
        sensitivity_atol(atol_y, theta, param_scale=4.0), rows([4.0, 4.0, 4.0])
    )
    np.testing.assert_allclose(
        sensitivity_atol(atol_y, theta, param_scale=[1.0, 10.0, 100.0]),
        rows([1.0, 10.0, 100.0]),
    )
    np.testing.assert_allclose(
        sensitivity_atol(atol_y, theta, sens_atol=1e-9, param_scale=4.0), np.full((3, 2), 1e-9)
    )
    np.testing.assert_allclose(
        sensitivity_atol(atol_y, theta, sens_atol=[1e-9, 1e-8, 1e-7]),
        np.repeat([[1e-9], [1e-8], [1e-7]], 2, axis=1),
    )


def test_sensitivity_request_carries_every_option(simple_model):
    """Each ``SensitivityConfig`` field reaches the resolved request the solve
    reads, and ``shared_factor=None`` is chosen from the parameter count."""
    options = aquakin.SensitivityConfig(
        rtol=1e-9, atol=1e-11, param_scale=3.0, shared_factor=False
    )
    request = sensitivity_request(simple_model, ["A_to_B.k"], options)
    assert request.free_idx.tolist() == [0]
    assert (request.sens_rtol, request.sens_atol, request.param_scale) == (1e-9, 1e-11, 3.0)
    assert request.shared_factor is False
    chosen = sensitivity_request(simple_model, ["A_to_B.k"], aquakin.SensitivityConfig())
    assert chosen.shared_factor is False and chosen.sens_rtol is None


def test_a_tighter_sensitivity_rtol_reaches_the_solve(simple_model):
    """``options=SensitivityConfig(rtol=1e-10)`` brings the batch ``dA/dk`` to
    the closed form ``-t exp(-k t)`` about a thousand times closer than the
    default (measured: 2e-5 against 2e-8 relative), so the option is used."""
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(T=293.15))
    p = simple_model.default_parameters()
    t = jnp.linspace(1.0, 40.0, 8)
    exact = -t * np.exp(-float(p[0]) * t)

    def error(options):
        _, S = reactor.solve_sensitivity(
            jnp.asarray([1.0, 0.0]), (0.0, 40.0), t, params=p,
            sens_params=["A_to_B.k"], options=options,
        )
        return float(np.max(np.abs(np.asarray(S[:, 0, 0]) - exact) / np.abs(exact)))

    default, tight = error(aquakin.SensitivityConfig()), error(aquakin.SensitivityConfig(rtol=1e-10))
    assert tight < 1e-6
    assert tight < default / 100


def test_shared_factor_matches_dense_single_param(simple_model):
    # The simultaneous corrector solves the same Newton system as the dense
    # path, so shared_factor=True must reproduce shared_factor=False exactly.
    cond = aquakin.SpatialConditions.uniform(T=293.15)
    reactor = aquakin.BatchReactor(simple_model, cond, settings=aquakin.SolverSettings(
        rtol=1e-11,
        atol=1e-13,
    ))
    C0 = jnp.asarray([1.0, 0.0])
    p = simple_model.default_parameters()
    k = float(p[0])
    t_eval = jnp.linspace(0.0, 20.0, 11)
    _, S_dense = reactor.solve_sensitivity(
        C0, (0.0, 20.0), t_eval, params=p, sens_params=["A_to_B.k"],
        options=aquakin.SensitivityConfig(shared_factor=False),
    )
    _, S_shared = reactor.solve_sensitivity(
        C0, (0.0, 20.0), t_eval, params=p, sens_params=["A_to_B.k"],
        options=aquakin.SensitivityConfig(shared_factor=True),
    )
    assert float(jnp.max(jnp.abs(S_dense - S_shared))) < 1e-12
    # and still exact against the closed form
    dA = -t_eval * jnp.exp(-k * t_eval)
    assert float(jnp.max(jnp.abs(S_shared[:, 0, 0] - dA))) < 1e-7


def test_shared_factor_matches_dense_multi_param():
    # Several parameters: the block-arrow forward substitution must match the
    # dense augmented solve to machine precision.
    net = aquakin.load_model("uv_h2o2")
    cond = net.default_conditions(1)
    C0 = net.default_concentrations()
    p = net.default_parameters()
    names = list(net.parameters)
    t_eval = jnp.linspace(0.0, 5.0, 6)
    r = aquakin.BatchReactor(net, cond)
    _, S_dense = r.solve_sensitivity(
        C0, (0.0, 5.0), t_eval, params=p, sens_params=names,
        options=aquakin.SensitivityConfig(shared_factor=False),
    )
    _, S_shared = r.solve_sensitivity(
        C0, (0.0, 5.0), t_eval, params=p, sens_params=names,
        options=aquakin.SensitivityConfig(shared_factor=True),
    )
    assert S_dense.shape == S_shared.shape == (6, net.n_species, len(names))
    assert float(jnp.max(jnp.abs(S_dense - S_shared))) < 1e-12


def test_simultaneous_corrector_solver_matches_dense_lu():
    # Unit test of the custom linear solver in isolation: on a hand-built
    # block-arrow operator M (identical diagonal D, S-blocks coupling only to y),
    # the simultaneous-corrector solve must equal a dense solve of M.
    import lineax as lx

    from aquakin.integrate._simultaneous_corrector import SimultaneousCorrector

    key = jax.random.PRNGKey(0)
    n, k = 4, 3
    kd, *kl = jax.random.split(key, 1 + k)
    D = jnp.eye(n) + 0.1 * jax.random.normal(kd, (n, n))   # well-conditioned
    Ls = [0.1 * jax.random.normal(kl[j], (n, n)) for j in range(k)]
    N = n * (1 + k)
    M = jnp.zeros((N, N))
    # diagonal blocks = D
    for b in range(1 + k):
        M = M.at[b * n:(b + 1) * n, b * n:(b + 1) * n].set(D)
    # off-diagonal: S_j block (row b=j+1) couples to y block (col 0) via L_j
    for j in range(k):
        M = M.at[(j + 1) * n:(j + 2) * n, 0:n].set(Ls[j])

    rng_b = jax.random.normal(jax.random.PRNGKey(1), (N,))
    operator = lx.MatrixLinearOperator(M)
    solver = SimultaneousCorrector(ndof=n, n_sens=k)
    # Forward solve M x = b via lineax (calls init then compute).
    sol = lx.linear_solve(operator, rng_b, solver)
    x_ref = jnp.linalg.solve(M, rng_b)
    assert float(jnp.max(jnp.abs(sol.value - x_ref))) < 1e-9
    # Transpose method: init -> transpose -> compute must solve M^T x = b.
    state = solver.init(operator, {})
    state_T, _ = solver.transpose(state, {})
    xT, result, _ = solver.compute(state_T, rng_b, {})
    xT_ref = jnp.linalg.solve(M.T, rng_b)
    assert float(jnp.max(jnp.abs(xT - xT_ref))) < 1e-9


def test_a_colored_corrector_forms_the_dense_blocks_and_solves_like_dense_lu():
    """On a block-tridiagonal ``J`` (10 cells of 2 states) whose ``L_j`` sit inside
    its pattern, the coloured corrector probes ``M`` in 6 products rather than 20,
    forms the same ``D`` and ``L_j`` as probing every state tangent, factorizes
    ``D`` with the block solve, and solves ``M x = b`` and ``M^T x = b`` like a
    dense solve of ``M``."""
    import lineax as lx

    from aquakin.integrate._simultaneous_corrector import SimultaneousCorrector
    from aquakin.integrate.banded import BlockTridiagonalLU

    cells, species, k = 10, 2, 2
    n = cells * species
    cell = np.arange(n) // species
    pattern = np.abs(cell[:, None] - cell[None, :]) <= 1
    rng = np.random.default_rng(0)
    J = rng.normal(size=(n, n)) * pattern
    Ls = [0.1 * rng.normal(size=(n, n)) * pattern for _ in range(k)]
    N = n * (1 + k)
    M = np.zeros((N, N))
    for b in range(1 + k):
        M[b * n : (b + 1) * n, b * n : (b + 1) * n] = np.eye(n) - 0.05 * J
    for j in range(k):
        M[(j + 1) * n : (j + 2) * n, :n] = Ls[j]
    operator = lx.MatrixLinearOperator(jnp.asarray(M))

    dense = SimultaneousCorrector(ndof=n, n_sens=k)
    colored = SimultaneousCorrector.colored(pattern, k)
    assert colored.colouring is not None
    assert colored.colouring.seed_matrix.shape == (n, 6)
    assert isinstance(colored.linear_solver, BlockTridiagonalLU)
    np.testing.assert_array_equal(
        np.asarray(colored._columns(operator, N, float)), M[:, :n]
    )
    np.testing.assert_array_equal(
        np.asarray(dense._columns(operator, N, float)), M[:, :n]
    )

    b = rng.normal(size=N)
    x = lx.linear_solve(operator, jnp.asarray(b), colored).value
    np.testing.assert_allclose(np.asarray(x), np.linalg.solve(M, b), rtol=0, atol=1e-12)
    state_T, _ = colored.transpose(colored.init(operator, {}), {})
    xT, _, _ = colored.compute(state_T, jnp.asarray(b), {})
    np.testing.assert_allclose(np.asarray(xT), np.linalg.solve(M.T, b), rtol=0, atol=1e-12)


def test_bad_sens_params_raise(simple_model):
    cond = aquakin.SpatialConditions.uniform(T=293.15)
    reactor = aquakin.BatchReactor(simple_model, cond)
    C0 = jnp.asarray([1.0, 0.0])
    p = simple_model.default_parameters()
    with pytest.raises(KeyError, match=r"Unknown parameter 'nope\.k'"):
        reactor.solve_sensitivity(C0, (0.0, 5.0), params=p, sens_params=["nope.k"])
    with pytest.raises(ValueError, match="non-empty list"):
        reactor.solve_sensitivity(C0, (0.0, 5.0), params=p, sens_params=[])
    with pytest.raises(IndexError, match="index 99 out of range"):
        reactor.solve_sensitivity(C0, (0.0, 5.0), params=p, sens_params=[99])


# --- Slow validation tests (stiff model; the headline claim) ----------


@pytest.mark.validation
def test_stiff_uncapped_finite_and_matches_capped_jacfwd(stiff_sewer_model):
    # The canonical stiff sewer-biofilm model, where AD through an uncapped
    # solve is the failure the dtmax cap exists to avoid: the augmented
    # forward-sensitivity solve -- uncapped -- is finite and matches a
    # tightly-capped jacfwd. This model also carries a positivity limiter, so
    # the limiter is part of f and the sensitivity sees it.
    net = stiff_sewer_model
    cond = net.default_conditions(1)
    C0 = net.default_concentrations()
    p = net.default_parameters()
    names = ["mu_h", "q_m"]
    idx = jnp.asarray([net.param_index[n] for n in names])
    t_eval = jnp.array([0.0, 0.05, 0.1])

    # Capped jacfwd reference (finite, the current workaround).
    capped = aquakin.BatchReactor(
        net, cond,
        settings=aquakin.SolverSettings(
            integrator=aquakin.IntegratorConfig(dtmax=3e-3),
            diff=aquakin.DifferentiationConfig(mode="forward", method="through_solve"),
        ),
    )

    # jacfwd over the compared parameters only (the rest held at p).
    def Cfn_capped(theta):
        return capped.solve(C0, (0.0, 0.1), t_eval, params=p.at[idx].set(theta)).C

    J_cap = jax.jacfwd(Cfn_capped)(p[idx])
    assert bool(jnp.all(jnp.isfinite(J_cap)))

    # Augmented forward sensitivity, uncapped -- finite and matching.
    r = aquakin.BatchReactor(net, cond)  # dtmax=None (uncapped)
    _, S = r.solve_sensitivity(C0, (0.0, 0.1), t_eval, params=p, sens_params=names)
    assert bool(jnp.all(jnp.isfinite(S)))
    # The augmented [y; S] solve and the capped jacfwd are two different methods;
    # on the default fast integrator (Kvaerno3, 3rd order) they agree to ~7e-6 on
    # this stiff net (it was <1e-6 on the old 5th-order Kvaerno5 default). The
    # point is that the uncapped augmented solve is finite and tracks jacfwd.
    assert float(jnp.max(jnp.abs(S - J_cap))) < 2e-5


@pytest.mark.validation
def test_shared_factor_biofilm_matches_dense(stiff_sewer_model):
    # On the stiff layered biofilm -- the regime the simultaneous corrector is
    # built for (ndof = n_comp * n_species is large, so sharing the diagonal-block
    # factorization across the sensitivity columns is the point) -- it must
    # reproduce the dense augmented solve to machine precision.
    net = stiff_sewer_model
    cond = net.default_conditions(1)
    n = net.n_species
    soluble = jnp.asarray([not s.startswith("X") for s in net.species])
    fixed = jnp.asarray([s == "X_I" for s in net.species])
    r = aquakin.BiofilmReactor(
        net, cond, n_layers=3, thickness=8e-4, area_per_volume=50.0,
        diffusivity=1e-4, boundary_layer=1e-4,
        soluble_mask=soluble, fixed_mask=fixed,
    )
    C0 = net.default_concentrations()
    p = net.default_parameters()
    names = ["mu_h", "q_m", "k_h2"]
    t_eval = jnp.array([0.0, 0.05])
    _, S_dense = r.solve_sensitivity(
        C0, (0.0, 0.05), t_eval, params=p, sens_params=names,
        options=aquakin.SensitivityConfig(shared_factor=False),
    )
    _, S_shared = r.solve_sensitivity(
        C0, (0.0, 0.05), t_eval, params=p, sens_params=names,
        options=aquakin.SensitivityConfig(shared_factor=True),
    )
    assert bool(jnp.all(jnp.isfinite(S_shared)))
    assert S_shared.shape == (2, n, 3)
    assert float(jnp.max(jnp.abs(S_dense - S_shared))) < 1e-8


@pytest.mark.validation
def test_state_derived_ph_jvp_flows_and_matches():
    # The WATS sewer model derives pH from the instantaneous state through a
    # charge-balance speciation solver. The JVP must flow through that solver, so
    # the augmented sensitivity matches a capped jacfwd with no special-casing.
    net = aquakin.load_model("wats_sewer")
    assert net.derived_fields == ["pH"]
    cond = net.default_conditions(1)
    C0 = net.default_concentrations()
    p = net.default_parameters()
    name = net.parameters[0]
    idx = jnp.asarray([net.param_index[name]])
    t_eval = jnp.array([0.0, 0.05, 0.1])

    capped = aquakin.BatchReactor(
        net, cond,
        settings=aquakin.SolverSettings(
            integrator=aquakin.IntegratorConfig(dtmax=1e-3),
            diff=aquakin.DifferentiationConfig(mode="forward", method="through_solve"),
        ),
    )

    # jacfwd over the one compared parameter only (the rest held at p), not
    # over the whole parameter vector.
    def Cfn(theta):
        return capped.solve(C0, (0.0, 0.1), t_eval, params=p.at[idx].set(theta)).C

    J = jax.jacfwd(Cfn)(p[idx])
    r = aquakin.BatchReactor(net, cond)
    _, S = r.solve_sensitivity(C0, (0.0, 0.1), t_eval, params=p, sens_params=[name])
    assert bool(jnp.all(jnp.isfinite(S)))
    # Absolute agreement; scale-robust since some species barely move.
    assert float(jnp.max(jnp.abs(S - J))) < 1e-6


def test_solve_sensitivity_integrates_with_the_reactors_integrator(simple_model):
    """The sensitivity solve uses the reactor's ``order`` / ``solver``, as
    ``solve`` does: an unknown order is refused, and first-order implicit Euler
    misses the closed form ``dA/dk = -t e^{-kt}`` by far more than the default
    Kvaerno3 at the same tolerance (it was bit-identical to the default)."""
    import diffrax

    cond = aquakin.SpatialConditions.uniform(T=293.15)
    C0 = jnp.asarray([1.0, 0.0])
    p = simple_model.default_parameters()
    k = float(p[0])
    exact = -10.0 * np.exp(-k * 10.0)

    def error(integrator):
        reactor = aquakin.BatchReactor(
            simple_model, cond, settings=aquakin.SolverSettings(rtol=1e-6, integrator=integrator)
        )
        _, S = reactor.solve_sensitivity(C0, (0.0, 10.0), params=p, sens_params=["A_to_B.k"])
        return abs(float(S[-1, 0, 0]) - exact)

    assert error(aquakin.IntegratorConfig()) < 1e-5
    assert error(aquakin.IntegratorConfig(solver=diffrax.ImplicitEuler())) > 1e-4
    with pytest.raises(ValueError, match=r"order must be one of \[3, 5\]; got 7"):
        error(aquakin.IntegratorConfig(order=7))
