"""The gradient of a fit whose start has an organism at exactly zero (#2159).

An organism that is neither there nor fed stays at zero, but the derivative of a
result by its seed grows backward in time as fast as the organism would grow forward.
Differentiating *through* the solve leaves round-off of that size in every other
derivative, finite and with no warning, so a fit stops where it started. The stable
adjoint keeps the two apart: :func:`default_gradient` takes it for a fit left at the
default ``diff``, where the reactor allows it, and :func:`warn_if_absent_grows` warns of
the fits that cannot take it. A fit that takes forward derivatives alone is right as it is
(:func:`differentiates_forward_only`), since those keep the organism's own at exactly zero
(:mod:`~aquakin.integrate.absent_tangents`).
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import diffrax
import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.tracing import is_traced
from aquakin.integrate._config import DifferentiationConfig, stable_adjoint_step_budget
from aquakin.integrate.batch import BatchReactor
from aquakin.integrate.biofilm import BiofilmSolution
from aquakin.integrate.calibration.multistart import _is_solve_failure
from aquakin.integrate.discrete_adjoint import has_esdirk_tableau
from aquakin.integrate.dispersed_flow import AxialFlowSolution, DispersedFlowReactor, TanksInSeries
from aquakin.utils.user_frames import USER_CALL_SKIP

if TYPE_CHECKING:
    from aquakin.core.model import CompiledModel
    from aquakin.integrate.calibration.objective import _FitConfig
    from aquakin.integrate.calibration.problem import _CalibrationProblem

#: The growth, as the logarithm of a ratio, past which the round-off can matter: a
#: derivative carries 16 digits, and ``ln(1e16) = 37``.
GROWTH_LIMIT = 30.0

#: Times along a solve at which the growth rate is read.
_SAMPLES = 201


def absent_organisms(model: CompiledModel, C0) -> list[str]:
    """The biomasses of ``model`` that a start of the fit has at exactly zero.

    Parameters
    ----------
    model : CompiledModel
        The model fitted; only the organisms its ``populations:`` block declares are
        known to be organisms.
    C0 : array-like or sequence of array-like
        The fit's initial state, or one per dataset, each ``(n_species,)`` or
        ``(n_cells, n_species)``.

    Returns
    -------
    list of str
        In the model's order; empty for a traced ``C0``, whose values are not known.
    """
    starts = list(C0) if isinstance(C0, (list, tuple)) else [C0]
    if any(is_traced(start) for start in starts):
        return []
    biomasses = [population.biomass for population in model.populations]
    columns = [model.species_index[name] for name in biomasses]
    absent = np.zeros(len(biomasses), dtype=bool)
    for start in starts:
        states = np.asarray(start, dtype=float)
        if states.ndim and states.shape[-1] == model.n_species:  # else refused later
            absent |= np.all(states.reshape(-1, model.n_species)[:, columns] == 0.0, axis=0)
    return [name for name, gone in zip(biomasses, absent, strict=True) if gone]


def _settings_the_stable_adjoint_refuses(reactor: BatchReactor) -> list[str]:
    """The settings of ``reactor``'s integrator that would make a fit by the stable
    adjoint fail, or stop short, where one through the solve does not."""
    budget = DifferentiationConfig().adjoint_max_steps
    refused = []
    if reactor.dtmax is not None:
        refused.append("dtmax")
    if not has_esdirk_tableau(reactor.solver):
        refused.append(f"solver={type(reactor.solver).__name__}()")
    if stable_adjoint_step_budget(reactor.max_steps, budget) < reactor.max_steps:
        refused.append(f"max_steps above {budget:,}")
    return refused


def default_gradient(reactor, absent: list[str]) -> str:
    """The reverse backend of a fit whose caller left ``diff`` at its default.

    ``"stable_adjoint"`` for a batch reactor with an ``absent`` organism, unless its
    integrator has a setting the stable solve does not take
    (:func:`_settings_the_stable_adjoint_refuses`). ``"jax_adjoint"`` otherwise. A class
    that solves in its own way is not taken for a batch.
    """
    a_batch = isinstance(reactor, BatchReactor) and type(reactor).solve is BatchReactor.solve
    if absent and a_batch and not _settings_the_stable_adjoint_refuses(reactor):
        return "stable_adjoint"
    return "jax_adjoint"


def differentiates_forward_only(reactor, cfg: _FitConfig) -> bool:
    """Whether a fit through the solve takes every derivative in forward mode, by a
    solver whose forward derivative keeps an absent organism's zero.

    ``mode="forward"`` alone does not say so: L-BFGS-B takes a reverse gradient
    whatever it says, and so does the finite-difference Laplace Hessian, which is the
    default and gives the standard deviations.
    """
    forward_fit = cfg.ad_mode == "forward" and cfg.optimizer == "gauss_newton"
    forward_laplace = not cfg.laplace or cfg.laplace_method == "gauss_newton"
    explicit = not isinstance(reactor.solver, diffrax.AbstractImplicitSolver)
    return forward_fit and forward_laplace and (has_esdirk_tableau(reactor.solver) or explicit)


def _slowest_washout(reactor) -> float:
    """The rate at which a flow at least carries an organism out: that of one mixed tank
    of the reactor's residence time; 0 where nothing flows through."""
    if isinstance(reactor, TanksInSeries):
        return 1.0 / reactor.residence_time
    if isinstance(reactor, DispersedFlowReactor):
        return reactor.velocity / reactor.length
    return 0.0


def growth_along_solve(
    reactor, problem: _CalibrationProblem, absent: list[str]
) -> dict[str, float]:
    """How much each absent organism would grow in the solves of the fit, were it there.

    Its own net growth rate, ``d(dX/dt)/dX`` at ``X = 0``, summed along one solve per
    dataset at the fit's starting parameters, in the compartment where it is highest. The rate at the start alone would miss an
    organism whose substrate appears later and accuse one whose oxygen runs out. In a
    reactor with a flow it is less the washout, taken as that of one mixed tank of the
    same residence time, the slowest there is.

    Returns
    -------
    dict of str to float
        The largest growth from one time to a later one, as the logarithm of a ratio.
    """
    model = reactor.model
    columns = jnp.array([model.species_index[name] for name in absent])
    params = problem.p0_full
    washout = _slowest_washout(reactor)

    def rate(state, column):
        def own(x):
            y = state.at[column].set(x)
            return model.dCdt(y, params[: model.n_params], reactor.conditions.fields, 0)[column]

        return jax.jvp(own, (0.0,), (1.0,))[1]

    rates = jax.jit(jax.vmap(jax.vmap(jax.vmap(rate, (None, 0)), (0, None)), (0, None)))
    growth = np.zeros(len(absent))
    for C0, _, (t0, t1), *_ in problem.datasets:
        times = jnp.linspace(t0, t1, _SAMPLES)
        solution = reactor.solve(C0, (t0, t1), t_eval=times, params=params)
        in_cells = isinstance(solution, (AxialFlowSolution, BiofilmSolution))
        states = solution.profile if in_cells else solution.C[:, None, :]
        # Where it grows fastest: what reaches the other cells grows with that one.
        net = np.asarray(jnp.max(rates(states, columns), axis=1)) - washout
        steps = 0.5 * (net[1:] + net[:-1]) * np.diff(np.asarray(times))[:, None]
        summed = np.concatenate([np.zeros((1, len(absent))), np.cumsum(steps, axis=0)])
        rise = np.max(summed - np.minimum.accumulate(summed, axis=0), axis=0)
        # One that arrives with a feed is not absent, and its derivative is an ordinary one.
        stays_absent = np.all(np.asarray(states)[..., np.asarray(columns)] == 0.0, axis=(0, 1))
        growth = np.maximum(growth, np.where(stays_absent, rise, 0.0))
    return dict(zip(absent, growth.tolist(), strict=True))


def warn_if_absent_grows(reactor, problem: _CalibrationProblem, absent: list[str]) -> None:
    """Warn that the gradient of a fit through the solve can be wrong, where an
    ``absent`` organism would grow by more than :data:`GROWTH_LIMIT`."""
    if not absent:
        return
    try:
        growth = growth_along_solve(reactor, problem, absent)
    except RuntimeError as exc:  # a failed solve is one, and so is a spent step budget
        if not _is_solve_failure(exc):
            raise
        return  # the fit's own first solve says what to do about it
    growing = [name for name, rise in growth.items() if rise > GROWTH_LIMIT]
    if not growing:
        return
    names = ", ".join(repr(name) for name in growing)
    warnings.warn(
        f"C0 has {names} at exactly 0, and it could grow in this reactor. The derivative by "
        "its seed then grows without bound, and its round-off can make the fit's gradient "
        "finite and wrong: the fit can stop where it started, with a standard deviation "
        f"far too small, and even say it converged. {_remedy(reactor)}",
        UserWarning,
        skip_file_prefixes=USER_CALL_SKIP,
    )


def _remedy(reactor) -> str:
    """What to change so that the fit's gradient is right."""
    if isinstance(reactor, BatchReactor):
        refused = _settings_the_stable_adjoint_refuses(reactor)
        settings = f", and {' and '.join(refused)} in the reactor's IntegratorConfig"
        return (
            f"Leave out diff{settings if refused else ''}: calibrate then uses the stable "
            "adjoint, which is right here."
        )
    return (
        "Set the rate constant it grows by to 0 in initial_params: with none there it "
        "does nothing else, and the fit's gradient is then right."
    )
