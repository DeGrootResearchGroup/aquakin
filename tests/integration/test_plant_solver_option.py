"""Plant.solve(solver=...) -- override the default Kvaerno5 integrator.

A lower-order ESDIRK (Kvaerno3) does less implicit linear algebra per step, a
speed lever on large stiff plants whose per-step cost is dominated by the
Jacobian factorisation. These tests check the override runs, agrees with the
default within tolerance, keys the compiled-solve cache by solver class, and is
rejected on the paths that manage their own integrator.
"""

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant.cstr import Aeration, CSTRUnit
from aquakin.plant.plant import Plant
from tests.finite_difference import central_fd


def _mini_plant(asm1):
    """A single aerated CSTR fed by a constant influent -- fast to solve."""
    plant = Plant("solver-opt", time_unit="d")
    plant.add_unit(CSTRUnit("tank", asm1, volume=1000.0,
                            input_port_names=["inlet"],
                            conditions={"T": 288.15},
                            aeration=Aeration(kla=240.0, do_sat=8.0)))
    plant.add_influent("feed", asm1.influent({"SS": 60.0, "SNH": 25.0, "XS": 80.0,
                                              "XB_H": 30.0}, Q=1000.0),
                       to="tank.inlet")
    return plant


def test_solver_override_runs_and_matches_default(asm1):
    plant = _mini_plant(asm1)
    y0 = plant.initial_state()
    t_eval = jnp.linspace(0.0, 2.0, 9)
    # The reference arm pins the old Kvaerno5/no-cap default to preserve the
    # default(K5)-vs-K3 contrast (the new Plant.solve default is K3 + factormax=3).
    base = plant.solve(t_span=(0.0, 2.0), t_eval=t_eval, y0=y0,
                       integrator=aquakin.IntegratorConfig(order=5, factormax=None))
    k3 = plant.solve(t_span=(0.0, 2.0), t_eval=t_eval, y0=y0,
                     integrator=aquakin.IntegratorConfig(solver=diffrax.Kvaerno3()))
    assert np.all(np.isfinite(np.asarray(k3.state)))
    rel = np.max(np.abs(np.asarray(k3.state[-1]) - np.asarray(base.state[-1]))
                 / (np.abs(np.asarray(base.state[-1])) + 1e-9))
    assert rel < 1e-3   # same trajectory, different integrator


def test_solver_override_keys_cache_by_class(asm1):
    plant = _mini_plant(asm1)
    y0 = plant.initial_state()
    t_eval = jnp.linspace(0.0, 1.0, 5)
    plant._jit_cache.clear()
    # Pin Kvaerno5 on the reference arm so it keys distinctly from the explicit
    # Kvaerno3 (the new default is itself K3).
    plant.solve(t_span=(0.0, 1.0), t_eval=t_eval, y0=y0,
                integrator=aquakin.IntegratorConfig(order=5, factormax=None))  # Kvaerno5
    n_after_default = len(plant._jit_cache)
    plant.solve(t_span=(0.0, 1.0), t_eval=t_eval, y0=y0,
                integrator=aquakin.IntegratorConfig(solver=diffrax.Kvaerno3()))
    assert len(plant._jit_cache) == n_after_default + 1   # distinct entry
    # A fresh instance of the same class reuses the entry (no new compile).
    plant.solve(t_span=(0.0, 1.0), t_eval=t_eval, y0=y0,
                integrator=aquakin.IntegratorConfig(solver=diffrax.Kvaerno3()))
    assert len(plant._jit_cache) == n_after_default + 1


def _evented_matches_plain(plant, integrator):
    """A solve through a time event with no reset gives the plain solve's state
    under the same ``integrator`` (#1423: ``events=`` takes its solver)."""
    y0 = plant.initial_state()
    t_eval = jnp.array([0.5, 1.0])
    plain = plant.solve(t_span=(0.0, 1.0), t_eval=t_eval, y0=y0, integrator=integrator)
    evented = plant.solve(t_span=(0.0, 1.0), t_eval=t_eval, y0=y0, integrator=integrator,
                          events=[aquakin.Event(at_times=[0.5])])
    assert evented.events_log == [(0.5, "event0")]
    a, b = np.asarray(plain.state), np.asarray(evented.state)
    # The evented solve restarts its steps at the event; both at the default
    # rtol = 1e-6, so compared two decades above it.
    np.testing.assert_allclose(b, a, rtol=1e-4, atol=1e-6 * np.max(np.abs(a)))


def test_solver_override_taken_with_events(asm1):
    _evented_matches_plain(_mini_plant(asm1), aquakin.IntegratorConfig(solver=diffrax.Kvaerno3()))


def test_factormax_runs_and_matches_default(asm1):
    plant = _mini_plant(asm1)
    y0 = plant.initial_state()
    t_eval = jnp.linspace(0.0, 2.0, 9)
    # Reference: the old no-cap default; capped: the factormax cap.
    base = plant.solve(t_span=(0.0, 2.0), t_eval=t_eval, y0=y0,
                       integrator=aquakin.IntegratorConfig(order=5, factormax=None))
    capped = plant.solve(t_span=(0.0, 2.0), t_eval=t_eval, y0=y0,
                         integrator=aquakin.IntegratorConfig(factormax=3.0))
    assert np.all(np.isfinite(np.asarray(capped.state)))
    rel = np.max(np.abs(np.asarray(capped.state[-1]) - np.asarray(base.state[-1]))
                 / (np.abs(np.asarray(base.state[-1])) + 1e-9))
    assert rel < 1e-3


def test_factormax_keys_cache(asm1):
    plant = _mini_plant(asm1)
    y0 = plant.initial_state()
    t_eval = jnp.linspace(0.0, 1.0, 5)
    plant._jit_cache.clear()
    # Pin no-cap on the reference arm so it keys distinctly from factormax=3 (the
    # new default itself caps factormax at 3).
    plant.solve(t_span=(0.0, 1.0), t_eval=t_eval, y0=y0,
                integrator=aquakin.IntegratorConfig(order=5, factormax=None))  # no cap
    n = len(plant._jit_cache)
    plant.solve(t_span=(0.0, 1.0), t_eval=t_eval, y0=y0,
                integrator=aquakin.IntegratorConfig(factormax=3.0))   # distinct
    assert len(plant._jit_cache) == n + 1


def test_factormax_honored_with_events(asm1):
    # factormax= is threaded into the located-event segmented solve, which builds
    # the same integrator config as a plain solve -- so it runs without error and
    # the event path does not silently drift onto a different integrator. (Only
    # solver=/colored_jacobian=True remain the opt-ins the segmented solve cannot
    # honour; those stay rejected with events=.)
    plant = _mini_plant(asm1)
    y0 = plant.initial_state()
    ev = aquakin.Event(at_times=[0.5])
    sol = plant.solve(t_span=(0.0, 1.0), t_eval=jnp.array([1.0]), y0=y0,
                      events=[ev],
                      integrator=aquakin.IntegratorConfig(factormax=3.0))
    assert jnp.all(jnp.isfinite(sol.state))


def _kvaerno3_loss(asm1):
    """The squared final SNH of the mini plant solved over 1 d with an explicit
    ``Kvaerno3``, as a function of a scale on every parameter and the AD mode."""
    plant = _mini_plant(asm1)
    y0 = plant.initial_state()
    snh = asm1.species_index["SNH"]

    def loss(scale, mode="reverse"):
        sol = plant.solve(t_span=(0.0, 1.0), t_eval=jnp.array([1.0]),
                          params=plant.default_parameters() * scale, y0=y0,
                          integrator=aquakin.IntegratorConfig(solver=diffrax.Kvaerno3()),
                          diff=aquakin.DifferentiationConfig(mode=mode, method="through_solve"))
        return jnp.sum(sol.state[-1, snh] ** 2)

    return loss


def test_solver_override_reverse_gradient_matches_a_central_difference(asm1):
    """jax.grad through the solve with a non-default solver matches a coarse
    central difference: the fast-tier check of the slow test below, without its
    forward-mode route. One jitted ``value_and_grad`` gives the gradient and
    the perturbed losses, so the solve compiles once. At a step of 1e-3 the
    difference quotient scatters by 2e-4 relative (see below); the tolerance is
    a decade above it."""
    value_and_grad = jax.jit(jax.value_and_grad(_kvaerno3_loss(asm1)))
    g = value_and_grad(1.0)[1]
    fd = central_fd(lambda s: value_and_grad(s[0])[0], jnp.asarray([1.0]), 0, rel_step=1e-3)
    assert float(g) == pytest.approx(fd, rel=2e-3)


@pytest.mark.slow
def test_solver_override_grad_flows(asm1):
    """jax.grad through the solve with a non-default solver matches forward
    mode through the same solve, and a coarse finite difference.

    Reverse and forward mode differentiate the same discrete solve along
    independent routes, so they agree to round-off. A finite difference is a
    weak reference here -- each perturbed solve takes a different adaptive step
    sequence, so the difference quotient scatters by ~1e-3 relative at a step
    of 1e-4 -- but it is the one check that does not go through AD at all.

    ``slow``: about 34 s on a CI runner, compiling the reverse-mode, the
    forward-mode and the plain solve. The fast tier checks the reverse gradient
    against the central difference (the test above).
    """
    loss = _kvaerno3_loss(asm1)
    g = jax.grad(loss)(1.0)
    assert jnp.isfinite(g)
    g_fwd = jax.jacfwd(lambda s: loss(s, mode="forward"))(1.0)
    assert float(g) == pytest.approx(float(g_fwd), rel=1e-10)
    # At a step of 1e-3 the scatter is 2e-4 relative (measured at steps 1e-5..1e-3
    # and rtol 1e-6..1e-9); the tolerance is a decade above it.
    fd = central_fd(lambda s: loss(s[0]), jnp.asarray([1.0]), 0, rel_step=1e-3)
    assert float(g) == pytest.approx(fd, rel=2e-3)


def test_dtmax_warns_when_time_unit_rescales(asm1):
    """``dtmax`` caps the step in the plant's native time while ``time_unit``
    rescales t_span / t_eval, so setting both is flagged, as
    ``BatchReactor.solve`` does; in native units nothing is flagged."""
    import warnings

    plant = _mini_plant(asm1)
    capped = dict(
        integrator=aquakin.IntegratorConfig(dtmax=0.01),
        diff=aquakin.DifferentiationConfig(method="through_solve"),  # the one dtmax serves
    )
    with pytest.warns(UserWarning, match=r"dtmax=0\.01 is in the native time unit \('d'\)"):
        plant.solve(t_span=(0.0, 1.0), time_unit="h", **capped)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plant.solve(t_span=(0.0, 1.0 / 24.0), **capped)


@pytest.mark.parametrize("colored", [False, True])
def test_persistent_newton_runs_and_matches_default(asm1, colored):
    """``persistent_newton=True`` changes only which steps the solve takes, so
    the trajectory agrees with the default solve to well within the tolerance,
    on the dense and the sparsity-coloured Jacobian alike; it is a separate
    compiled program from the default."""
    plant = _mini_plant(asm1)
    y0 = plant.initial_state()
    t_eval = jnp.linspace(0.0, 2.0, 9)
    plant._jit_cache.clear()
    base = plant.solve(t_span=(0.0, 2.0), t_eval=t_eval, y0=y0,
                       integrator=aquakin.IntegratorConfig(colored_jacobian=colored))
    n_after_default = len(plant._jit_cache)
    persistent = plant.solve(
        t_span=(0.0, 2.0), t_eval=t_eval, y0=y0,
        integrator=aquakin.IntegratorConfig(colored_jacobian=colored, persistent_newton=True))
    assert len(plant._jit_cache) == n_after_default + 1
    a, b = np.asarray(base.state), np.asarray(persistent.state)
    # Both solves are at the default rtol=1e-6; two decades above it.
    np.testing.assert_allclose(b, a, rtol=1e-4, atol=1e-6 * np.max(np.abs(a)))


def test_persistent_newton_taken_with_events(asm1):
    """The located-event solve runs the persistent chord as the plain solve does."""
    _evented_matches_plain(_mini_plant(asm1), aquakin.IntegratorConfig(persistent_newton=True))


def test_persistent_newton_rejected_with_forward_fast(asm1):
    """``forward_fast`` runs its own stage iteration, so it names the opt-in
    among the settings it cannot honour."""
    plant = _mini_plant(asm1)
    with pytest.raises(ValueError, match="forward_fast cannot honour integrator persistent_newton"):
        plant.solve(t_span=(0.0, 1.0), t_eval=jnp.array([1.0]), y0=plant.initial_state(),
                    forward_fast=True,
                    integrator=aquakin.IntegratorConfig(persistent_newton=True))
