"""Integration tests: PFR against analytical first-order decay along x."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin


def test_pfr_first_order_decay(simple_model):
    """For uniform conditions, PFR decay matches batch decay with t = x/v."""
    conditions = aquakin.SpatialConditions.uniform(1, T=293.15)
    velocity = 0.5  # m/s
    length = 5.0  # m -> residence time 10 s
    reactor = aquakin.PlugFlowReactor(
        simple_model,
        conditions,
        n_points=11,
        length=length,
        velocity=velocity,
    )
    C0 = jnp.asarray([1.0, 0.0])
    params = simple_model.default_parameters()
    k = float(params[0])

    sol = reactor.solve(C0, params=params)

    tau = sol.x / velocity
    analytical_A = jnp.exp(-k * tau)
    assert jnp.allclose(sol.C_named("A"), analytical_A, atol=1e-5, rtol=1e-4)


def test_pfr_inlet_matches_C0(simple_model):
    conditions = aquakin.SpatialConditions.uniform(1, T=293.15)
    reactor = aquakin.PlugFlowReactor(
        simple_model,
        conditions,
        n_points=5,
        length=2.0,
        velocity=1.0,
    )
    C0 = jnp.asarray([0.75, 0.25])
    sol = reactor.solve(C0, params=simple_model.default_parameters())
    assert float(sol.C[0, 0]) == 0.75
    assert float(sol.C[0, 1]) == 0.25


def test_pfr_grad_through_solve_matches_closed_form(simple_model):
    """``jax.grad`` through the PFR solve gives the closed-form gradient.

    With ``B(x) = 1 - exp(-k tau)``, ``tau = x / v``, the loss
    ``sum_x B(x)**2`` has ``dL/dk = sum_x 2 B(x) tau exp(-k tau)``.
    """
    conditions = aquakin.SpatialConditions.uniform(1, T=293.15)
    reactor = aquakin.PlugFlowReactor(
        simple_model, conditions, n_points=11, length=5.0, velocity=0.5
    )
    C0 = jnp.asarray([1.0, 0.0])

    def loss(params):
        sol = reactor.solve(C0, params=params)
        return jnp.sum(sol.C_named("B") ** 2)

    params = simple_model.default_parameters()
    g = jax.grad(loss)(params)
    tau = reactor.solve(C0, params=params).x / 0.5
    decay = jnp.exp(-float(params[0]) * tau)
    expected = float(jnp.sum(2.0 * (1.0 - decay) * tau * decay))
    # The forward solve matches the closed form to rtol 1e-4 (see above); the
    # gradient through the same adaptive solve is held a decade looser.
    assert float(g[0]) == pytest.approx(expected, rel=1e-3)


def test_pfr_rejects_invalid_geometry(simple_model):
    conditions = aquakin.SpatialConditions.uniform(1, T=293.15)
    with pytest.raises(ValueError, match="n_points must be >= 2"):
        aquakin.PlugFlowReactor(simple_model, conditions, n_points=1, length=1.0, velocity=1.0)
    with pytest.raises(ValueError, match="length must be positive"):
        aquakin.PlugFlowReactor(simple_model, conditions, n_points=5, length=-1.0, velocity=1.0)
    with pytest.raises(ValueError, match="velocity must be positive"):
        aquakin.PlugFlowReactor(simple_model, conditions, n_points=5, length=1.0, velocity=0.0)


def test_pfr_conditions_override_shape_mismatch_rejected(simple_model):
    """If the override has a different n_locations the x_grid is invalid."""
    conditions = aquakin.SpatialConditions.uniform(1, T=293.15)
    reactor = aquakin.PlugFlowReactor(
        simple_model, conditions, n_points=5, length=2.0, velocity=1.0
    )
    overlay = aquakin.SpatialConditions.uniform(3, T=293.15)
    with pytest.raises(ValueError, match="conditions override must have n_locations=1"):
        reactor.solve(
            jnp.asarray([1.0, 0.0]),
            params=simple_model.default_parameters(),
            conditions=overlay,
        )


def test_pfr_direct_adjoint_enables_forward_mode(simple_model):
    """With adjoint=DirectAdjoint the PFR solve is forward-mode differentiable
    (jacfwd), which the default RecursiveCheckpointAdjoint (a reverse-only
    custom_vjp) rejects. Closes the adjoint-asymmetry gap with BatchReactor.

    The output is the summed product ``sum_x B(x)``, whose closed-form derivative
    is ``sum_x tau exp(-k tau)`` with ``tau = x / v``."""

    conditions = aquakin.SpatialConditions.uniform(1, T=293.15)
    reactor = aquakin.PlugFlowReactor(
        simple_model, conditions, n_points=5, length=10.0, velocity=1.0,
        settings=aquakin.SolverSettings(
            diff=aquakin.DifferentiationConfig(mode="forward", method="through_solve"),
        ),
    )
    C0 = jnp.asarray([1.0, 0.0])

    def out(p):
        return jnp.sum(reactor.solve(C0, params=p).C_named("B"))

    params = simple_model.default_parameters()
    J = jax.jacfwd(out)(params)
    tau = reactor.solve(C0, params=params).x / 1.0
    expected = float(jnp.sum(tau * jnp.exp(-float(params[0]) * tau)))
    assert float(J[0]) == pytest.approx(expected, rel=1e-3)


_DOSED_DECAY = """\
model: {name: dosed_decay}
species:
  - {name: A, units: mol/L, default_concentration: 1.0, phase: soluble}
  - {name: B, units: mol/L, default_concentration: 0.0, phase: soluble}
conditions:
  - {name: f, units: "-", default: 1.0, description: "Dimensionless rate multiplier."}
reactions:
  - name: A_to_B
    rate: "k * [A] * {f}"
    parameters:
      k: {value: 0.1, units: 1/s}
    stoichiometry: {A: -1, B: 1}
"""


@pytest.fixture(scope="module")
def dosed_decay_model(tmp_path_factory):
    """First-order decay ``k * [A] * f`` with a dimensionless multiplier ``f``,
    a condition that is not a temperature, so any value along the reactor is valid."""
    path = tmp_path_factory.mktemp("dosed") / "dosed_decay.yaml"
    path.write_text(_DOSED_DECAY)
    return aquakin.load_model_from_file(path)


def _spiked_pfr(model):
    """A PFR whose condition field is raised at one node of a 201-node grid.

    The rate is ``k * [A] * f`` (k = 0.1, v = 1), so the outlet is
    ``A(L) = exp(-k * D)`` with the dose ``D`` the trapezoid integral of ``f``
    over the grid, which linear interpolation reproduces exactly.
    """
    f = np.full(201, 0.01)
    f[127] = 40.0
    conditions = aquakin.SpatialConditions(fields={"f": jnp.asarray(f)})
    reactor = aquakin.PlugFlowReactor(model, conditions, 5, 100.0, 1.0)
    dose = float(np.trapezoid(f, np.linspace(0.0, 100.0, 201)))
    return reactor, dose


def test_pfr_one_node_feature_is_not_stepped_over(dosed_decay_model):
    """A feature one grid node wide (a lamp bank, a dosing zone) is resolved at
    default settings. The adaptive step used to span it with no stage inside
    and return ``exp(-k * 0.01 * L)`` (0.905 against 0.123)."""
    reactor, dose = _spiked_pfr(dosed_decay_model)
    sol = reactor.solve(jnp.asarray([1.0, 0.0]))
    # The adaptive solve is held a decade above its default rtol (1e-6).
    assert float(sol.C[-1, 0]) == pytest.approx(np.exp(-0.1 * dose), rel=1e-5)


def test_pfr_sensitivity_resolves_one_node_feature(dosed_decay_model):
    """The forward sensitivity steps to the condition grid as ``solve`` does:
    ``dA(L)/dk = -D exp(-k D)`` across a one-node spike."""
    reactor, dose = _spiked_pfr(dosed_decay_model)
    sol, S = reactor.solve_sensitivity(
        jnp.asarray([1.0, 0.0]),
        params=dosed_decay_model.default_parameters(),
        sens_params=[0],
    )
    assert float(sol.C[-1, 0]) == pytest.approx(np.exp(-0.1 * dose), rel=1e-5)
    assert float(S[-1, 0, 0]) == pytest.approx(-dose * np.exp(-0.1 * dose), rel=1e-4)


@pytest.mark.parametrize("scale", [1e-2, 1e-5])
def test_default_atol_follows_an_inlet_below_the_reference(reference_one_model, scale):
    """An inlet ``scale`` times below the model's reference concentration is
    solved to the accuracy ``rtol`` gives at the reference, on the solve and
    the forward sensitivity alike: the default absolute floor is lowered with
    the inlet. ``A(x) = scale exp(-k x / v)``, ``dA/dk = -(x / v) A``."""
    reactor = aquakin.PlugFlowReactor(
        reference_one_model, aquakin.SpatialConditions.uniform(1, T=293.15), 11, 50.0, 1.0
    )
    params = reference_one_model.default_parameters()
    C0 = jnp.asarray([scale, 0.0])
    sol = reactor.solve(C0)
    sens_sol, S = reactor.solve_sensitivity(C0, params=params, sens_params=["A_to_B.k"])
    x = np.asarray(sol.x)
    exact = scale * np.exp(-0.1 * x)
    # rtol 1e-6 accumulates to ~4e-5 over the span (as for the batch reactor);
    # 2e-4 leaves a factor of five. The unscaled floor gave 2.4e-3 and 0.47.
    for s in (sol, sens_sol):
        np.testing.assert_allclose(s.C_named("A"), exact, rtol=2e-4, atol=0)
    np.testing.assert_allclose(S[1:, 0, 0], -x[1:] * exact[1:], rtol=2e-3, atol=0)


def test_pfr_atol_set_after_a_solve_is_used_by_the_next_solve(simple_model):
    """The PFR compiles its ``atol`` into the solve, so the compile-cache key
    must follow a later ``reactor.atol``: the next solve equals, bit for bit,
    that of a PFR built with it (issue #1486)."""
    def pfr(**settings):
        return aquakin.PlugFlowReactor(
            simple_model, aquakin.SpatialConditions.uniform(1, T=293.15), n_points=11,
            length=5.0, velocity=0.5, settings=aquakin.SolverSettings(rtol=1e-2, **settings))

    C0 = jnp.asarray([1.0, 0.0])
    reactor = pfr()
    first = reactor.solve(C0).C
    reactor.atol = [1e-12, 1e-12]
    later = reactor.solve(C0).C
    np.testing.assert_array_equal(later, pfr(atol=[1e-12, 1e-12]).solve(C0).C)
    assert np.max(np.abs(np.asarray(later - first))) > 1e-6
