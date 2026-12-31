"""The solver and autodiff configuration objects, the AD-mode helpers, the
finite-gradient check, and the structural ``Reactor`` protocols.

Not part of the public API; ``aquakin.integrate._common`` re-exports every name.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import diffrax
import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.conditions import refuse_conditions_on_other_scale
from aquakin.core.model import CompiledModel
from aquakin.core.tracing import is_traced

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.conditions import SpatialConditions


# --- Public solver / autodiff configuration objects --------------------------


@dataclass(frozen=True)
class IntegratorConfig:
    """The integrator / step-size configuration for a solve.

    A single frozen value object centralising the per-step solver settings that
    used to be scattered as loose keyword arguments on ``Plant.solve`` and the
    reactor constructors. Passed as ``integrator=IntegratorConfig(...)`` to
    ``Plant.solve``, and to a reactor inside its :class:`SolverSettings`; the
    default flips the public solve stack to the fast configuration (Kvaerno3 +
    a capped step-growth factor + an auto colored Jacobian).

    ``rtol`` / ``atol`` are also separate arguments of ``Plant.solve`` and
    separate fields of :class:`SolverSettings`. Left at ``None`` here (the
    default), those are used; given here, they replace them, so one
    ``IntegratorConfig`` can carry a solve's tolerances to a caller that takes
    only an integrator (:func:`~aquakin.plant.calibrate_plant`, say).

    Parameters
    ----------
    order : int
        ESDIRK order: ``3`` -> ``Kvaerno3`` (the new fast default, fewer stages),
        ``5`` -> ``Kvaerno5`` (the robust higher-order method). Ignored when
        ``solver`` is given.
    factormax : float, optional
        Cap on the PID controller's per-step growth factor (diffrax default 10).
        A smaller cap (default 3) damps the overshoot-then-reject oscillation on a
        stiff forced system. ``None`` keeps the diffrax default.
    colored_jacobian : {"auto", True, False}
        Sparse (colored-AD) materialisation of the per-step implicit Jacobian.
        See ``Plant.solve`` for the full semantics. A
        :class:`~aquakin.DispersedFlowReactor` or :class:`~aquakin.TanksInSeries`
        honours it in ``solve``: ``"auto"`` colours one of at least 50 states and
        factorizes the step's banded matrix block by block; the results are the
        dense solve's to round-off. Their ``solve_sensitivity`` colours the
        simultaneous corrector's blocks the same way from 120 states, unless
        ``SensitivityConfig(shared_factor=False)`` turns the corrector off, and
        their ``steady_state`` colours its iterations and its gradient from 50
        states. Other reactors ignore it.
    dtmax : float, optional
        Maximum integrator step size (``None`` = uncapped). Set it for a
        reverse-mode gradient *through* a stiff solve (the ``through_solve``
        differentiation method); the cap-free ``stable`` method does not need it.
    max_steps : int
        Maximum number of internal solver steps. A reverse-mode ``stable``
        discrete adjoint is bounded by the smaller of this and
        :attr:`DifferentiationConfig.adjoint_max_steps`.
    solver : diffrax.AbstractSolver, optional
        An explicit solver object that overrides ``order`` and is honoured
        verbatim (the one escape hatch). ``None`` builds the canonical solver of
        ``order``.
    rtol : float, optional
        Relative tolerance. ``None`` (default) keeps the solve's own ``rtol``;
        a value replaces it.
    atol : float or array-like, optional
        Absolute tolerance, in any form the solve's ``atol`` takes. ``None``
        (default) keeps the solve's own ``atol``; a value replaces it.
    persistent_newton : bool
        Let each implicit stage's chord (simplified Newton) iteration keep going,
        up to the solver's iteration budget, while it converges. ``False``
        (default) gives up after two iterations
        unless the second has already met the tolerance, however fast the
        iteration converges; the step is then rejected and retried smaller.
        Where a rate turns sharply (an ion driven onto its solubility, whose
        rate Jacobian grows like the inverse of its concentration) that can
        reject every representable step, so the step size shrinks to zero and
        the solve stops on its step budget; ``True`` gets through. It changes
        which steps a solve takes, so results differ from the default within
        the tolerances. It applies to the canonical solver of ``order``, so it
        cannot be combined with ``solver``, and it reaches every solve that
        honours ``solver`` and a reactor's ``solve_sensitivity``.
    reuse_jacobian : bool
        Keep the state Jacobian over many steps, forming it again only when a
        stage's iteration slows or fails, instead of at every step. ``False``
        (default) forms it at every step. ``True`` saves time, once compiled,
        on a long run or a repeated solve of a plant, where forming the
        Jacobian is much of the cost: about 20 to 40 % on BSM1, BSM2 and A2O
        at the default ``rtol=1e-6``, with about the default's error. At
        ``rtol=1e-4`` the average error can double. On a small, very
        stiff system at ``rtol=1e-8`` the error reached 15 tolerances where
        the default's was below 1.
        A model without ``clip_negative_states`` whose rates run away once a
        state turns negative does so at more tolerances than by default; the
        solve then gives a :class:`~aquakin.NegativeStateWarning`.
        Leave it off for a solve under ``jax.vmap``, which forms the Jacobian at
        every step anyway, and where accuracy matters more than time. It is a
        form of the third-order method, so it needs ``order=3`` and cannot be
        combined with ``solver``; nor with ``persistent_newton``, since its
        stages already iterate while they converge. ``Plant.solve`` (with
        its gradients and ``events``) and a reactor's ``solve`` take it;
        ``forward_fast=True``, a reactor's ``solve_sensitivity`` and
        ``DifferentiationConfig(adjoint_low_memory=True)`` refuse it.

    Raises
    ------
    ValueError
        If ``persistent_newton`` is combined with an explicit ``solver``, or
        ``reuse_jacobian`` with a ``solver``, an ``order`` other than 3 or
        ``persistent_newton``.

    Examples
    --------
    >>> integrator = aquakin.IntegratorConfig(rtol=1e-8, max_steps=1_000_000)
    >>> sol = plant.solve((0.0, 14.0), integrator=integrator)  # doctest: +SKIP
    """

    order: int = 3
    factormax: float | None = 3.0
    colored_jacobian: bool | str = "auto"
    dtmax: float | None = None
    max_steps: int = 100_000
    solver: diffrax.AbstractSolver | None = None
    rtol: float | None = None
    atol: Any = None
    persistent_newton: bool = False
    reuse_jacobian: bool = False

    def __post_init__(self) -> None:
        if self.reuse_jacobian:
            self._check_reuse()
        if self.persistent_newton and self.solver is not None:
            raise ValueError(
                "persistent_newton applies to the canonical solver of `order`; "
                "with an explicit `solver`, give its root finder yourself."
            )

    def _check_reuse(self) -> None:
        """Refuse what ``reuse_jacobian`` cannot be combined with."""
        if self.solver is not None:
            raise ValueError(
                "reuse_jacobian=True chooses its own solver, a form of the third-order "
                "method, so an explicit `solver` cannot be given with it. Drop one."
            )
        if self.order != 3:
            raise ValueError(
                "reuse_jacobian=True works with the third-order method only; "
                f"got order={self.order!r}. Use order=3, or drop reuse_jacobian."
            )
        if self.persistent_newton:
            raise ValueError(
                "reuse_jacobian and persistent_newton cannot be combined: with "
                "reuse_jacobian=True each stage already iterates while it converges. "
                "Drop one. If a solve with reuse_jacobian=True stopped advancing, use "
                "persistent_newton=True alone: it forms a new Jacobian at every step."
            )

    def tolerances(self, rtol: float, atol: Any) -> tuple[float, Any]:
        """The ``(rtol, atol)`` a solve runs with, given its own.

        Parameters
        ----------
        rtol : float
            The solve's own relative tolerance.
        atol : float, array-like or None
            The solve's own absolute tolerance.

        Returns
        -------
        tuple
            ``(rtol, atol)``, each this config's value when it gives one and
            otherwise the solve's.
        """
        return (
            rtol if self.rtol is None else self.rtol,
            atol if self.atol is None else self.atol,
        )


@dataclass(frozen=True)
class DifferentiationConfig:
    """How a gradient / sensitivity flows through a solve.

    A single frozen value object replacing the old AD selectors (``adjoint=``,
    ``gradient=``, ``ad_mode=``, ``check_finite=``, ``stable_adjoint_max_steps=``).
    Passed as ``diff=DifferentiationConfig(...)`` to ``Plant.solve`` and the
    analysis entry points, and to a reactor inside its :class:`SolverSettings`.

    Parameters
    ----------
    mode : {"reverse", "forward"}
        Autodiff direction. ``"reverse"`` (default) is the calibration-gradient
        direction (``jax.grad`` / a discrete adjoint); ``"forward"`` is the
        sensitivity-screen direction (``jax.jacfwd`` / a variational solve).
    method : {"stable", "through_solve"}
        How the adjoint / sensitivity is *formed* for the chosen ``mode``.

        - ``mode="reverse", method="stable"`` (the default) -- a plant uses the
          cap-free hand-written discrete adjoint (the old
          ``gradient="stable_adjoint"`` / ``"auto"`` routing: a concrete forward
          solve still takes the fast cached path, a differentiated solve takes the
          discrete adjoint). For a **reactor** it depends on the entry point. A
          bare ``reactor.solve`` under ``jax.grad`` has no stable adjoint: it
          always differentiates through the solve with
          ``RecursiveCheckpointAdjoint``, whatever ``method`` is, so a stiff model
          needs a ``dtmax`` cap there. :func:`~aquakin.calibrate` with
          ``method="stable"`` does not call ``reactor.solve``: it fits a batch
          reactor through the cap-free ESDIRK discrete adjoint
          (:func:`~aquakin.esdirk_adjoint_solve`) on the reactor's model, with the
          reactor's integrator order.
        - ``mode="reverse", method="through_solve"`` -- differentiate *through*
          the diffrax solve (``RecursiveCheckpointAdjoint``; the old
          ``gradient="jax_adjoint"``). Needs a ``dtmax`` cap for a stiff model.
        - ``mode="forward", method="stable"`` -- the augmented ``[y; S]``
          variational solve (cap-free, exact). Routed through
          ``solve_sensitivity`` / ``augmented_forward_sensitivity``.
        - ``mode="forward", method="through_solve"`` -- ``jax.jvp`` / ``jacfwd``
          via a forward-capable adjoint (``DirectAdjoint`` / ``ForwardMode``).
    check_finite : bool
        Raise a friendly error if a freshly computed gradient/Jacobian is
        non-finite, instead of returning silent ``NaN`` values.
    adjoint_max_steps : int
        Buffer length for the discrete-adjoint backward scan (the old
        ``stable_adjoint_max_steps``); set it to a tight upper bound on the
        forward step count. The forward solve must fit in the buffer, so its
        step budget, and the buffer, are the smaller of this and the
        integrator's ``max_steps``.
    adjoint_low_memory : bool
        Low-memory mode for the ``method="stable"`` discrete adjoint. ``False``
        (default) saves each forward step's dense-output stage increments, so the
        backward reconstructs the stages cheaply -- but the saved buffer is
        ``~n_stages`` × the trajectory. ``True`` stores the step states and one
        state-sized vector per step (what the step began from), and **replays**
        each forward step in the backward pass for its stages, so the dense
        buffer is never allocated -- trading compute (about one more forward
        step per step) for memory when that buffer is the binding constraint on
        a long, large-state plant solve. Each mode's gradient is that of its own
        forward solve, but the two modes compile different forward programs,
        whose rounding can differ enough for the adaptive controller to accept
        different steps, so the two gradients can differ by about the solver
        tolerance (see "Differentiation options" in
        ``docs/sensitivity_and_calibration.md``).
        Reverse ``method="stable"`` only -- ignored for a ``through_solve`` or
        forward solve. Set ``adjoint_max_steps`` to a tight bound first, since
        the saved buffer is sized by it (see "Differentiation options" in
        ``docs/sensitivity_and_calibration.md``).
    """

    mode: str = "reverse"
    method: str = "stable"
    check_finite: bool = True
    adjoint_max_steps: int = 100_000
    adjoint_low_memory: bool = False

    # -- Decoding the (mode, method) vocabulary -----------------------------
    #
    # The public (mode, method) meaning is owned here rather than re-decoded in
    # each entry point (calibrate / sensitivity / dgsm / Plant.solve), so a change
    # to the config's semantics -- or a new (mode, method) pairing -- lands in one
    # place instead of being mirrored across every consumer.

    def validated(self) -> DifferentiationConfig:
        """Validate the ``mode`` / ``method`` vocabulary; return ``self``.

        Raises ``ValueError`` for an out-of-range ``mode`` or ``method``. This is
        the vocabulary check only -- whether a *particular* consumer serves a
        given valid pairing (e.g. ``Plant.solve`` rejecting the ``forward`` +
        ``stable`` augmented solve) is that consumer's own guard.
        """
        if self.mode not in ("reverse", "forward"):
            raise ValueError(f"diff.mode must be 'reverse' or 'forward'; got {self.mode!r}.")
        if self.method not in ("stable", "through_solve"):
            raise ValueError(
                f"diff.method must be 'stable' or 'through_solve'; got {self.method!r}."
            )
        return self

    def forms_jacfwd(self) -> bool:
        """Whether the AD direction is forward (``jax.jacfwd`` / a variational
        solve) rather than reverse (``jax.grad`` / a discrete adjoint)."""
        return self.mode == "forward"

    def gradient_backend(self) -> str:
        """The reverse-adjoint backend this config selects.

        ``"stable_adjoint"`` for the cap-free hand-written discrete adjoint
        (``method="stable"``), or ``"jax_adjoint"`` for differentiating *through*
        the diffrax solve (``method="through_solve"``). This is the canonical
        ``method`` -> backend meaning the calibration entry points consume; the
        plant *solve* routes ``method="stable"`` through its own ``"auto"``
        dispatch instead (see :meth:`Plant._resolve_diff_config`).
        """
        return "stable_adjoint" if self.method == "stable" else "jax_adjoint"

    def reactor_adjoint(self):
        """The diffrax adjoint object a reactor / plant solve should carry.

        No diffrax adjoint object is the hand-written ("stable") reverse adjoint,
        so reverse mode always carries the default ``RecursiveCheckpointAdjoint``
        (signalled by ``None``); the discrete adjoint is invoked explicitly by the
        callers that use it (``Plant.solve`` under reverse-mode AD and
        :func:`~aquakin.calibrate` with ``method="stable"``). ``method`` matters
        only for *forward* mode: ``through_solve`` -> a forward-capable
        ``DirectAdjoint`` (:func:`forward_adjoint`); ``stable`` -> the augmented
        ``solve_sensitivity`` backend, invoked explicitly (not via this adjoint),
        so ``None`` is still returned.
        """
        if self.mode == "forward" and self.method == "through_solve":
            return forward_adjoint()
        return None


# --- The differentiation settings that error messages advise ------------------
#
# Every remedy that tells a user how to change the AD direction or adjoint names
# one of these, so the advice cannot drift from the real keyword arguments.

#: The forward-mode setting of an entry point that builds the forward-capable
#: adjoint itself (``sensitivity``, ``dgsm``).
FORWARD_DIFF = 'diff=aquakin.DifferentiationConfig(mode="forward")'
#: The forward-mode setting of a reactor (or ``Plant.solve``) or of ``calibrate``:
#: forward-mode autodiff *through* the solve. ``method="stable"`` is the reverse
#: discrete adjoint, so a bare ``mode="forward"`` does not give this.
FORWARD_THROUGH_SOLVE_DIFF = (
    'diff=aquakin.DifferentiationConfig(mode="forward", method="through_solve")'
)
#: The Gauss-Newton optimizer a forward-mode fit is advised to pair with
#: :data:`FORWARD_THROUGH_SOLVE_DIFF`.
GAUSS_NEWTON_OPTIMIZER = 'optimizer=aquakin.OptimizerConfig(method="gauss_newton")'
#: The cap-free reverse-mode setting (the hand-written discrete adjoint).
STABLE_REVERSE_DIFF = 'diff=aquakin.DifferentiationConfig(method="stable")'
#: Forward mode with the stable method: the plant's augmented variational solve,
#: refused by a fit and by ``Plant.solve`` (which do not serve it).
FORWARD_STABLE_DIFF = 'diff=aquakin.DifferentiationConfig(mode="forward", method="stable")'
#: How to make a solve the user builds forward-mode differentiable.
FORWARD_REACTOR_REMEDY = (
    f"build the reactor with settings=aquakin.SolverSettings({FORWARD_THROUGH_SOLVE_DIFF}) "
    "(or pass that diff= to Plant.solve), which gives the solve a forward-capable adjoint"
)
#: How to cap a reactor's step for a reverse-mode gradient through a stiff solve.
DTMAX_REACTOR_SETTINGS = (
    "settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(dtmax=...))"
)
#: How to cap ``Plant.solve``'s step (the plant takes its integrator directly).
DTMAX_PLANT_INTEGRATOR = "integrator=aquakin.IntegratorConfig(dtmax=...)"
#: How to let implicit stages keep iterating while they converge, for a reactor
#: and for ``Plant.solve``.
PERSISTENT_NEWTON_REACTOR_SETTINGS = (
    "settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(persistent_newton=True))"
)
PERSISTENT_NEWTON_PLANT_INTEGRATOR = "integrator=aquakin.IntegratorConfig(persistent_newton=True)"
#: What follows them, for a solve that runs with the setting they exclude.
PERSISTENT_NOT_REUSE = "(in place of reuse_jacobian=True, if that is set)"
#: Why a solve that keeps its Jacobian cannot have the low-memory adjoint.
LOW_MEMORY_NOT_REUSE = (
    "adjoint_low_memory=True (low_memory=True) replays each step from its "
    "start, which reuse_jacobian=True does not allow: a step also depends on "
    "the Jacobian kept from earlier ones. Drop one of the two."
)
#: The reverse-mode setting that differentiates *through* the solve (the JAX
#: adjoint, which a ``dtmax`` cap applies to), as opposed to the stable method.
THROUGH_SOLVE_DIFF = 'diff=aquakin.DifferentiationConfig(method="through_solve")'


def stable_adjoint_step_budget(max_steps: int, adjoint_max_steps: int) -> int:
    """The step budget of a ``stable`` discrete-adjoint solve.

    The discrete adjoint's forward pass saves every step into a buffer that its
    backward scan walks, so the forward budget and the buffer length are one
    number. It honours both limits a caller can set: the integrator's
    ``max_steps`` (the budget of every other solve) and
    ``DifferentiationConfig.adjoint_max_steps`` (the buffer).

    Parameters
    ----------
    max_steps : int
        The integrator's step budget (:attr:`IntegratorConfig.max_steps`).
    adjoint_max_steps : int
        The discrete adjoint's buffer length
        (:attr:`DifferentiationConfig.adjoint_max_steps`).

    Returns
    -------
    int
        ``min(max_steps, adjoint_max_steps)``.
    """
    return min(int(max_steps), int(adjoint_max_steps))


def refuse_stable_dtmax(
    dtmax: float | None, dtmax_setting: str, *, offer_through_solve: bool = True
) -> None:
    """Refuse a ``dtmax`` cap on a solve differentiated by the stable method.

    The stable discrete adjoint integrates with its own step control and never
    reads ``dtmax``, so a cap alongside it would be silently ignored. The
    reactor fit (``calibrate``), ``Plant.solve`` and
    ``Plant.adjoint_trajectory`` refuse it through this one function, so they
    give the same advice.

    Parameters
    ----------
    dtmax : float or None
        The cap the caller's integrator carries.
    dtmax_setting : str
        How the caller set it, named in the message
        (:data:`DTMAX_REACTOR_SETTINGS` or :data:`DTMAX_PLANT_INTEGRATOR`).
    offer_through_solve : bool, optional
        Whether to advise :data:`THROUGH_SOLVE_DIFF` for a capped solve. Pass
        ``False`` from an entry point that is the stable adjoint alone, which
        has no through-solve form. Default ``True``.

    Raises
    ------
    ValueError
        If ``dtmax`` is not ``None``.
    """
    if dtmax is None:
        return
    remedy = f" Use {THROUGH_SOLVE_DIFF} if you need the dtmax cap." if offer_through_solve else ""
    raise ValueError(
        f"{STABLE_REVERSE_DIFF} forms its own discrete adjoint and controls its "
        f"own steps, so it takes no dtmax cap; do not also pass {dtmax_setting}."
        f"{remedy}"
    )


@dataclass(frozen=True)
class SolverSettings:
    """The tolerances and solver configuration of a reactor, in one value.

    Every reactor takes its solver configuration as one ``settings=`` value
    (:class:`~aquakin.BatchReactor`, :class:`~aquakin.PlugFlowReactor`,
    :class:`~aquakin.BiofilmReactor`, :class:`~aquakin.ParticleTrackReactor`,
    :class:`~aquakin.CFDReactor`, :class:`~aquakin.DispersedFlowReactor`,
    :class:`~aquakin.TanksInSeries`), so the defaults are the same for all of
    them and a configuration can be built once and reused.

    Parameters
    ----------
    rtol : float
        Relative tolerance for the ODE solver.
    atol : float or array-like, optional
        Absolute tolerance: a scalar, a ``(n_species,)`` array applied in every
        cell, or one value per state. ``None`` (default) uses the per-species
        noise floor ``rtol`` times the model's reference concentrations (its
        ``default_concentration`` values), so it tightens with ``rtol``.
        :class:`~aquakin.BatchReactor`, :class:`~aquakin.CFDReactor`,
        :class:`~aquakin.PlugFlowReactor` and
        :class:`~aquakin.ParticleTrackReactor` lower that floor in proportion
        when the largest entry of the starting state is below the largest
        reference, so a run far below the reference scale is still solved to
        ``rtol``. A species started far below the rest
        needs its own entry (``model.atol({...})``).
    integrator : IntegratorConfig
        Integrator / step-size configuration.
    diff : DifferentiationConfig
        Autodiff configuration.

    Notes
    -----
    An ``integrator`` that gives ``rtol`` or ``atol`` replaces the field of the
    same name, so a settings value always holds the tolerances its reactor
    runs with.

    Raises
    ------
    ValueError
        If ``integrator`` sets ``reuse_jacobian`` and ``diff`` the
        low-memory stable adjoint.

    Examples
    --------
    >>> settings = aquakin.SolverSettings(
    ...     rtol=1e-8, integrator=aquakin.IntegratorConfig(dtmax=0.01))
    >>> reactor = aquakin.BatchReactor(model, conditions, settings=settings)
    """

    rtol: float = 1e-6
    atol: object = None
    integrator: IntegratorConfig = IntegratorConfig()
    diff: DifferentiationConfig = DifferentiationConfig()

    def __post_init__(self) -> None:
        rtol, atol = self.integrator.tolerances(self.rtol, self.atol)
        object.__setattr__(self, "rtol", rtol)
        object.__setattr__(self, "atol", atol)
        stable = self.diff.gradient_backend() == "stable_adjoint" and not self.diff.forms_jacfwd()
        if stable and self.diff.adjoint_low_memory and self.integrator.reuse_jacobian:
            raise ValueError(LOW_MEMORY_NOT_REUSE)


# --- AD-mode helpers (hide the diffrax adjoint plumbing) ---------------------


def forward_adjoint() -> diffrax.AbstractAdjoint:
    """Return the diffrax adjoint that supports forward-mode autodiff.

    A thin, dependency-free alias for ``diffrax.DirectAdjoint()``, the adjoint a
    reactor carries when built with
    ``settings=aquakin.SolverSettings(diff=aquakin.DifferentiationConfig(
    mode="forward", method="through_solve"))`` (see
    :meth:`DifferentiationConfig.reactor_adjoint`). The default
    ``RecursiveCheckpointAdjoint`` registers a ``custom_vjp`` that rejects
    forward mode. Reactors take ``settings=SolverSettings(diff=...)``, not an
    adjoint object; use this alias only where a raw diffrax adjoint is wanted (a
    hand-written ``diffrax.diffeqsolve``, or :func:`with_adjoint`).
    """
    return diffrax.DirectAdjoint()


def with_adjoint(reactor, adjoint):
    """Return a shallow copy of ``reactor`` with its adjoint strategy replaced.

    Reactors are stateless after construction and read ``self.adjoint`` at solve
    time, so a shallow copy with a swapped ``adjoint`` is a valid forward-/
    reverse-capable variant of the same reactor. Used by ``calibrate`` /
    ``sensitivity`` to build the right adjoint internally from the
    ``diff.mode`` of their :class:`DifferentiationConfig`, so ``diffrax`` never
    appears in user code.

    The clone gets fresh, empty per-instance compile caches (every ``*_cache``
    dict attribute, e.g. ``_jit_cache`` / ``_sens_jit_cache``). A shallow copy
    would otherwise share those dicts with the original, so a solve compiled
    with the old adjoint could be reused by the clone (and vice versa).
    """
    return _clone_reactor(reactor, adjoint=adjoint)


def with_dtmax(reactor, dtmax):
    """Return a shallow copy of ``reactor`` whose integrator caps the step at ``dtmax``.

    The copy keeps everything else the reactor was built with -- its geometry,
    its tolerances and the adjoint it carries -- which rebuilding it from a
    model, conditions and settings would not: a biofilm reactor's layers and
    the forward-capable adjoint ``calibrate`` swaps in are not among those
    arguments. Its compile caches start empty, as for :func:`with_adjoint`.

    Parameters
    ----------
    reactor : Reactor
        The reactor to copy.
    dtmax : float or None
        The step cap, in the model's native time unit; ``None`` removes it.

    Returns
    -------
    Reactor
        The copy.
    """
    return _clone_reactor(reactor, dtmax=dtmax)


@runtime_checkable
class InletClockReactor(Protocol):
    """A reactor that carries an inlet written as an expression of time.

    ``with_inlet_clock(time_unit)`` gives a copy that reads ``t`` in its own
    inlet's expressions in ``time_unit`` when a solve names no unit itself.
    """

    def with_inlet_clock(self, time_unit: str) -> Any: ...


def on_inlet_clock(reactor, time_unit: str | None):
    """``reactor`` with its own inlet read on the clock of a call in ``time_unit``.

    ``reactor.solve(time_unit=...)`` reads ``t`` in the inlet's expressions in
    that unit. A caller that converts its times itself and solves in native time
    (a fit, a Fisher information) solves this copy instead, so the inlet means
    what it does in the solve the times came from. A reactor with no such inlet,
    or a call with no unit, gives ``reactor`` itself.
    """
    if time_unit is None or not isinstance(reactor, InletClockReactor):
        return reactor
    return reactor.with_inlet_clock(time_unit)


def _clone_reactor(reactor, **attributes):
    """A shallow copy of ``reactor`` with ``attributes`` set and empty compile caches.

    Every ``*_cache`` dict attribute (``_jit_cache``, ``_sens_jit_cache``, ...)
    is replaced by a fresh one: a shallow copy would otherwise share the dicts
    with the original, so a solve compiled under the old settings could be
    reused by the copy, and the other way round.
    """
    clone = copy.copy(reactor)
    for name, value in attributes.items():
        setattr(clone, name, value)
    for name, value in list(vars(clone).items()):
        if name.endswith("_cache") and isinstance(value, dict):
            setattr(clone, name, {})
    return clone


def settings_snapshot(reactor):
    """A copy of ``reactor`` as it stands, for a compiled program to be built from.

    JAX traces a kept program again after its caches are cleared, for an argument
    of another type, and when the program was copied with its reactor. A program
    that reads its reactor then compiles the settings the reactor holds at that
    moment, under a key that names the ones it was built with, and gives that
    answer to every reactor sharing it: a copy, or another of equal settings. So
    a program takes its right-hand side from this copy, which no edit of the
    reactor reaches, its conditions edited in place included.

    The copy shares the reactor's arrays and holds none of its compiled programs.
    It is made without the reactor's own copy or assignment methods, which a
    subclass can have changed, and keeps whatever else a subclass holds.

    Parameters
    ----------
    reactor : Reactor
        The reactor a program is about to be built from.

    Returns
    -------
    Reactor
        The copy.
    """
    snapshot = object.__new__(type(reactor))
    held = vars(snapshot)
    held.update(vars(reactor))
    held.update({name: {} for name in ("_jit_cache", "_sens_jit_cache") if name in held})
    # The one setting that can be edited in place: another ``fields``, the same arrays.
    held["_conditions"] = conditions = copy.copy(reactor.conditions)
    conditions.fields = dict(conditions.fields)
    return snapshot


def check_finite_gradient(value, *, what: str, remedy: str) -> None:
    """Raise a friendly ``RuntimeError`` if ``value`` is non-finite.

    The silent-NaN footgun of differentiating a stiff solve: the gradient comes
    back ``NaN``/``Inf`` and nothing says why. Call this on a freshly computed
    gradient/Jacobian to convert that into an actionable error.

    Parameters
    ----------
    value : array-like
        The gradient or Jacobian to check.
    what : str
        Short noun for the message (e.g. ``"calibration gradient"``).
    remedy : str
        The concrete fix to suggest.
    """
    if not bool(np.isfinite(np.asarray(value)).all()):
        raise RuntimeError(
            f"The {what} is non-finite (NaN/Inf). This is almost always the "
            f"reverse-mode adjoint of a stiff solve overflowing, not a bug in "
            f"your model. {remedy}"
        )


class SolverAttributes:
    """The attributes :func:`~aquakin.integrate._solver.init_solver_settings`
    stores on a reactor, declared, and the reactor's live ``atol``.

    No values or ``__init__``. Every reactor that calls
    ``init_solver_settings`` inherits this class (through
    :class:`GradientCheckMixin`, or directly), so a type checker, and a reader,
    sees what ``self.model`` or ``self.dtmax`` is where the reactor reads it.

    ``atol`` is a property, so a solve reads the tolerances the reactor holds
    now: an ``atol`` set after construction is used as given, and a defaulted
    one (``SolverSettings(atol=None)``) is resolved from the current ``rtol``,
    so a later ``rtol`` change moves it too. The reactor sets it up with
    :func:`~aquakin.integrate._solver.init_atol`.

    ``integrator`` is a property too: the :class:`IntegratorConfig` the
    reactor was given, with the ``dtmax``, ``max_steps``, ``order``,
    ``factormax`` and ``solver`` it holds now, so a solve that reads the config
    (the forward sensitivity) runs what ``solve`` runs after any of them is set.
    """

    model: CompiledModel
    rtol: float
    _integrator_given: IntegratorConfig
    _configured_solver: diffrax.AbstractSolver | None
    diff: DifferentiationConfig
    adjoint: diffrax.AbstractAdjoint | None
    dtmax: float | None
    max_steps: int
    order: int
    factormax: float | None
    solver: diffrax.AbstractSolver | None
    atol_reference_scale: float | None
    _atol_given: Any
    _resolve_atol: Callable[..., jnp.ndarray]
    _default_reference_scale: float | None

    @property
    def integrator(self) -> IntegratorConfig:
        """The integrator configuration the reactor's solves run with.

        The config the reactor was given (``SolverSettings.integrator``), with
        the step settings it holds now. The solver is the one ``solve`` uses
        (``self.solver``, already configured, so ``persistent_newton`` and
        ``reuse_jacobian`` are carried in it), so one setting has one value whichever reads it.
        While the reactor holds the settings it was given, this is the given
        config itself.
        """
        given = self._integrator_given
        held = (self.dtmax, self.max_steps, self.order, self.factormax)
        if held == (given.dtmax, given.max_steps, given.order, given.factormax) and (
            self.solver is self._configured_solver
        ):
            return given
        return replace(
            given,
            dtmax=self.dtmax,
            max_steps=self.max_steps,
            order=self.order,
            factormax=self.factormax,
            solver=self.solver,
            persistent_newton=False,
            reuse_jacobian=False,
        )

    @property
    def atol(self) -> jnp.ndarray:
        """The absolute tolerance the next solve uses, resolved against ``rtol``.

        The value set (``SolverSettings.atol``, or a later assignment) is
        resolved to the reactor's state shape; ``None`` gives the default noise
        floor at the current ``rtol``. The resolved array is kept while neither
        changes, so a solve that hits the compile cache resolves nothing.
        """
        given, rtol = self._atol_given, self.rtol
        memo = self.__dict__.get("_atol_memo")
        if memo is not None and memo[0] is given and memo[1] == rtol:
            return memo[2]
        # A first read inside a trace (a solve under jax.jit) still resolves a
        # concrete value to a concrete array, which can be kept; one resolved
        # from a traced atol belongs to that trace and is not kept.
        with jax.ensure_compile_time_eval():
            atol = self._resolve_atol(given, rtol=rtol)
        if not is_traced(atol):
            self._atol_memo = (given, rtol, atol)
        return atol

    @atol.setter
    def atol(self, value: Any) -> None:
        # Resolve now, so a value of the wrong shape is refused where it is set.
        self._resolve_atol(value, rtol=self.rtol)
        self._atol_given = value
        # An explicit atol is used as given; only the default floor is lowered
        # for a start below the model's reference scale.
        self.atol_reference_scale = self._default_reference_scale if value is None else None


class GradientCheckMixin(SolverAttributes):
    """Give every reactor a finiteness check for a hand-rolled reverse gradient.

    A reverse-mode gradient (``jax.grad``/``jax.jacrev``) taken *directly*
    through a stiff model's :meth:`solve` -- a user's own loss + optimizer,
    outside :func:`aquakin.calibrate` / :func:`aquakin.sensitivity`, which guard
    this internally -- can return silent ``NaN``/``Inf`` when the integrator step
    is uncapped (the backward accumulation overflows; see the ``dtmax`` note on
    the reactor). Nothing raises, so the garbage gradient flows into the
    optimizer and the run "works" but never converges.

    This mixin adds :meth:`check_gradient_finite`, a one-call guard the DIY user
    wraps their gradient in. The remedy it suggests is tailored to whether the
    reactor already caps ``dtmax``.
    """

    def check_gradient_finite(self, grad_value, *, what: str = "gradient"):
        """Raise a friendly error if a reverse-mode gradient is non-finite.

        Wrap a freshly computed ``jax.grad`` result through this reactor's
        ``solve`` to turn a silent non-finite gradient into an actionable error::

            g = reactor.check_gradient_finite(jax.grad(loss)(params))

        Parameters
        ----------
        grad_value : array-like
            The gradient/Jacobian to check (returned unchanged when finite, so
            the call composes inline).
        what : str, optional
            Short noun for the message (default ``"gradient"``).

        Returns
        -------
        The ``grad_value`` argument, unchanged.

        Raises
        ------
        RuntimeError
            If ``grad_value`` contains any non-finite entry.
        """
        if getattr(self, "dtmax", None) is None:
            remedy = (
                "A reverse-mode gradient through a stiff solve overflows in the "
                "backward pass when the integrator step is uncapped. Build the "
                f"reactor with a dtmax cap ({DTMAX_REACTOR_SETTINGS}, a small "
                "multiple of the fastest reaction timescale), "
                "or differentiate in forward mode (jax.jacfwd): "
                f"{FORWARD_REACTOR_REMEDY}. aquakin.calibrate (cap-free for a "
                f"BatchReactor with {STABLE_REVERSE_DIFF}) and aquakin.sensitivity (with "
                f"{FORWARD_DIFF}) handle this for you."
            )
        else:
            remedy = (
                f"The reactor already caps dtmax={self.dtmax}; if the gradient is "
                "still non-finite, tighten dtmax further, or check the model, "
                "data and parameter ranges."
            )
        check_finite_gradient(grad_value, what=what, remedy=remedy)
        return grad_value


class ReactorSolution(Protocol):
    """What a reactor's ``solve`` returns, as far as its consumers read it: the
    concentrations ``C`` (a :class:`~aquakin.BatchSolution`, a
    :class:`~aquakin.PFRSolution`, ...; each adds its own time or space axes)."""

    C: jnp.ndarray


@runtime_checkable
class Reactor(Protocol):
    """Structural type for the solve-based reactors that ``sensitivity`` /
    ``fit`` / ``calibrate`` / ``profile_likelihood`` consume.

    Declares the contract those consumers actually rely on: the compiled
    ``model``, the five solver settings every reactor exposes (set uniformly
    by :func:`init_solver_settings` + :func:`resolve_state_atol`), and a
    ``solve(C0, ..., params=...)`` whose other arguments are reactor-specific
    (a batch/biofilm reactor takes ``t_span`` / ``t_eval``; a PFR fixes its grid
    at construction; a particle reactor takes neither). ``CFDReactor`` is
    deliberately **not** a ``Reactor`` -- it exposes ``step()``, not ``solve()``.

    A reactor that also carries spatially-varying ``conditions`` (batch / PFR /
    biofilm) satisfies the narrower :class:`ConditionedReactor`; a particle
    reactor carries a ``track`` instead and does not.
    """

    model: CompiledModel
    rtol: float
    atol: float | jnp.ndarray
    diff: DifferentiationConfig
    adjoint: diffrax.AbstractAdjoint | None
    dtmax: float | None
    max_steps: int
    order: int
    factormax: float | None
    solver: diffrax.AbstractSolver | None
    atol_reference_scale: float | None

    @property
    def integrator(self) -> IntegratorConfig:
        """The integrator configuration the reactor's solves run with
        (:attr:`SolverAttributes.integrator`); read-only."""
        ...

    def solve(
        self, C0: jnp.ndarray, *args: Any, **kwargs: Any
    ) -> ReactorSolution:  # pragma: no cover - a Protocol signature
        """Integrate from ``C0``; consumers pass ``params=`` and the reactor's own
        arguments (``t_span`` / ``t_eval`` for a batch reactor) by keyword."""
        ...


@runtime_checkable
class ConditionedReactor(Reactor, Protocol):
    """A :class:`Reactor` that exposes spatially-varying ``conditions``.

    The batch / PFR / biofilm reactors carry a :class:`SpatialConditions`, so a
    consumer that differentiates through condition fields (e.g.
    :func:`aquakin.sensitivity`) requires this narrower type; a particle reactor,
    which carries a ``track`` instead, is a :class:`Reactor` but not a
    ``ConditionedReactor``.
    """

    conditions: SpatialConditions


@runtime_checkable
class EditableReactor(Protocol):
    """A reactor with settings of its own that can be assigned after it is built.

    They are what its solves read besides the solver settings and the conditions
    every reactor has: a residence time, a biofilm's exchange area. A program
    compiled from the reactor is keyed on them, so one compiled before an
    assignment is not used after it.
    """

    def _settings_read_at_solve(self) -> tuple:
        """Their values now, hashable, equal for settings that compile one program."""
        ...


class FixedWhenBuilt:
    """A reactor some of whose attributes cannot be assigned once it is built.

    Its constructor lays a grid out from them, or works out transport
    coefficients, so a new value would be ignored or used in part. The attributes
    a solve reads for itself are not among them, and can be assigned.

    Attributes
    ----------
    _fixed : tuple of str
        The names, each set once, by the constructor.
    """

    _fixed: tuple[str, ...] = ()

    def __setattr__(self, name: str, value) -> None:
        if name in self._fixed and name in self.__dict__:
            raise AttributeError(
                f"{type(self).__name__}.{name} is fixed when the reactor is built: its grid and "
                f"transport are worked out from it. Build a new reactor with the {name} you want."
            )
        super().__setattr__(name, value)


class ScaleCheckedConditions:
    """A reactor's ``conditions``, checked for a temperature on the wrong scale
    wherever the reactor receives them.

    A Celsius ``T`` given to a kelvin model (or the other way round) changes every
    temperature-corrected rate by about ``theta ** 273`` and solves without
    complaint, so it is refused on every route in: construction, assigning
    ``reactor.conditions`` afterwards, and a solve's ``conditions=`` override
    (:meth:`_active_conditions`), each through
    :func:`~aquakin.core.conditions.refuse_conditions_on_other_scale`. A traced
    field (a derivative with respect to a condition) cannot be read and passes.
    The reactor sets ``model`` before its conditions.
    """

    model: CompiledModel
    _conditions: SpatialConditions

    @property
    def conditions(self) -> SpatialConditions:
        """The reactor's own conditions."""
        return self._conditions

    @conditions.setter
    def conditions(self, value: SpatialConditions) -> None:
        self._conditions = self._checked_conditions(value)

    def _checked_conditions(self, conditions: SpatialConditions) -> SpatialConditions:
        """``conditions``, refused if a temperature reads as the other scale."""
        refuse_conditions_on_other_scale(
            self.model.condition_units, conditions.fields, type(self).__name__
        )
        return conditions

    def _active_conditions(self, override: SpatialConditions | None) -> SpatialConditions:
        """The conditions of a call: its checked ``override``, or the reactor's own."""
        return self.conditions if override is None else self._checked_conditions(override)
