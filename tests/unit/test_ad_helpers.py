"""AD-mode helpers that hide the diffrax adjoint plumbing."""

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.integrate._common import (
    GradientCheckMixin,
    check_finite_gradient,
    forward_adjoint,
    with_adjoint,
    with_dtmax,
)
from aquakin.integrate.batch import BatchReactor
from aquakin.integrate.biofilm import BiofilmReactor
from aquakin.integrate.particle import ParticleTrackReactor
from aquakin.integrate.pfr import PlugFlowReactor


def test_forward_adjoint_is_direct_adjoint():
    assert isinstance(forward_adjoint(), diffrax.DirectAdjoint)
    # Also exported at the package level.
    assert isinstance(aquakin.forward_adjoint(), diffrax.DirectAdjoint)


def test_with_adjoint_swaps_adjoint_without_mutating_original(simple_model):
    base = aquakin.BatchReactor(
        simple_model, aquakin.SpatialConditions.uniform(T=293.15)
    )
    assert base.adjoint is None
    fwd = with_adjoint(base, forward_adjoint())
    assert isinstance(fwd.adjoint, diffrax.DirectAdjoint)
    assert base.adjoint is None                  # original untouched
    assert fwd.model is base.model           # shallow copy shares the model


def test_with_dtmax_keeps_what_the_reactor_was_built_with(simple_model):
    """The copy carries the new step cap and keeps the rest: a biofilm
    reactor's layers and an adjoint swapped in after construction, neither of
    which a reactor rebuilt from (model, conditions, settings) would have."""
    base = with_adjoint(
        BiofilmReactor(
            simple_model,
            aquakin.SpatialConditions.uniform(T=293.15),
            n_layers=4,
            thickness=1e-3,
            area_per_volume=100.0,
            diffusivity=1e-3,
            boundary_layer=1e-4,
        ),
        forward_adjoint(),
    )
    capped = with_dtmax(base, 0.05)
    assert capped.dtmax == 0.05
    assert capped.integrator.dtmax == 0.05
    assert base.dtmax is None and base.integrator.dtmax is None  # original untouched
    assert capped.n_layers == 4
    assert capped.adjoint is base.adjoint
    caches = [n for n, v in vars(base).items() if n.endswith("_cache") and isinstance(v, dict)]
    assert caches
    for name in caches:
        assert getattr(capped, name) == {}
        assert getattr(capped, name) is not getattr(base, name)


def test_check_finite_gradient_passes_and_raises():
    check_finite_gradient(jnp.array([1.0, 2.0]), what="grad", remedy="do X")
    with pytest.raises(RuntimeError, match=r"non-finite.*do X"):
        check_finite_gradient(jnp.array([1.0, jnp.nan]), what="grad", remedy="do X")
    with pytest.raises(RuntimeError, match=r"non-finite.*do X"):
        check_finite_gradient(jnp.array([jnp.inf]), what="grad", remedy="do X")


def test_check_finite_gradient_is_public():
    """The DIY checker is exported at the package level so a user with their own
    loss + optimizer can guard a gradient without reaching into a submodule."""
    assert aquakin.check_finite_gradient is check_finite_gradient


def test_every_reactor_has_gradient_check():
    """All reactor types inherit the finiteness-check mixin -- the raw-jax.grad
    silent-non-finite footgun is guardable from any reactor."""
    for cls in (BatchReactor, PlugFlowReactor, BiofilmReactor,
                ParticleTrackReactor):
        assert issubclass(cls, GradientCheckMixin)


def test_check_gradient_finite_returns_finite_and_raises_on_nan(simple_model):
    reactor = aquakin.BatchReactor(
        simple_model, aquakin.SpatialConditions.uniform(T=293.15)
    )
    finite = jnp.array([1.0, 2.0, 3.0])
    # Returns the value unchanged so it composes inline.
    assert reactor.check_gradient_finite(finite) is finite
    with pytest.raises(RuntimeError, match="non-finite"):
        reactor.check_gradient_finite(jnp.array([1.0, jnp.nan]))


def test_check_gradient_finite_remedy_depends_on_dtmax(simple_model):
    """An uncapped reactor's remedy points at the dtmax cap / forward mode; a
    capped reactor's remedy notes the cap is already set."""
    cond = aquakin.SpatialConditions.uniform(T=293.15)
    nan = jnp.array([jnp.nan])

    uncapped = aquakin.BatchReactor(simple_model, cond)          # dtmax=None
    with pytest.raises(RuntimeError, match="dtmax cap"):
        uncapped.check_gradient_finite(nan)

    capped = aquakin.BatchReactor(
        simple_model, cond,
        settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(dtmax=1e-3)))
    with pytest.raises(RuntimeError, match="already caps dtmax"):
        capped.check_gradient_finite(nan)


def test_check_gradient_finite_guards_a_real_gradient(simple_model):
    """End-to-end: a real reverse-mode gradient through a solve (keyword
    ``params``, the documented DIY-loss pattern) passes the guard unchanged and
    equals the closed form. For ``A -> B`` at rate ``k [A]``,
    ``B(t) = A0 (1 - exp(-k t))``, so ``dB(t)/dk = A0 t exp(-k t)``."""
    reactor = aquakin.BatchReactor(
        simple_model, aquakin.SpatialConditions.uniform(1, T=293.15)
    )
    A0, t_end = 1.0, 10.0
    C0 = jnp.asarray([A0, 0.0])
    params = simple_model.default_parameters()
    k = float(params[0])

    def loss(p):
        return reactor.solve(C0, params=p, t_span=(0.0, t_end)).C[-1, 1]

    raw = jax.grad(loss)(params)
    g = reactor.check_gradient_finite(raw, what="my gradient")
    assert g is raw
    # The default solve meets the closed form to about rtol 1e-4, so its
    # gradient is held to a decade above that.
    assert float(g[0]) == pytest.approx(A0 * t_end * np.exp(-k * t_end), rel=1e-3)


# --- DifferentiationConfig decode (centralized on the config) --------------

def test_diff_config_validated_accepts_and_rejects():
    """The (mode, method) vocabulary check lives on the config, so every consumer
    validates identically instead of re-open-coding the same guard."""
    from aquakin.integrate._common import DifferentiationConfig as DC

    # a valid config returns itself (chainable)
    cfg = DC(mode="reverse", method="stable")
    assert cfg.validated() is cfg
    with pytest.raises(ValueError, match=r"diff\.mode must be"):
        DC(mode="sideways").validated()
    with pytest.raises(ValueError, match=r"diff\.method must be"):
        DC(method="not_a_method").validated()


def test_diff_config_gradient_backend_maps_method():
    """method -> reverse-adjoint backend is owned by the config (the mapping the
    calibration entry points used to each open-code)."""
    from aquakin.integrate._common import DifferentiationConfig as DC

    assert DC(method="stable").gradient_backend() == "stable_adjoint"
    assert DC(method="through_solve").gradient_backend() == "jax_adjoint"


def test_diff_config_forms_jacfwd_is_forward_mode():
    from aquakin.integrate._common import DifferentiationConfig as DC

    assert DC(mode="forward").forms_jacfwd() is True
    assert DC(mode="reverse").forms_jacfwd() is False


def test_diff_config_reactor_adjoint_only_for_forward_through_solve():
    """Only forward + through_solve carries a forward-capable adjoint object;
    every other pairing leaves the reactor on its reverse default (None)."""
    from aquakin.integrate._common import DifferentiationConfig as DC

    assert isinstance(
        DC(mode="forward", method="through_solve").reactor_adjoint(),
        diffrax.DirectAdjoint,
    )
    assert DC(mode="reverse", method="stable").reactor_adjoint() is None
    assert DC(mode="reverse", method="through_solve").reactor_adjoint() is None
    # forward + stable is the augmented variational solve (invoked explicitly),
    # so the reactor still carries the reverse default here.
    assert DC(mode="forward", method="stable").reactor_adjoint() is None
