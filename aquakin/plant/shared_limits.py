"""Bringing a fit back inside a limit that several fitted settings share.

An optimizer bounds each fitted setting by itself. A limit on several together (a
splitter's fractions sum to at most 1) it cannot see: inside a solve the unit brings
them within it (:class:`~aquakin.plant.units.SharedLimitUnit`), so past the limit the
fit's misfit has a flat valley, and a search that steps into it settles there, on
values the plant cannot be given and that need not fit well.

The unit says which values it ran at. They are within the limit and give the same
results, and from there the search sees the slope that leads inside again. So a fit
that ends past a shared limit is continued once from those values.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from aquakin.integrate._transforms import to_unconstrained
from aquakin.plant.flow_setpoint import checked_settings, setting_limits
from aquakin.plant.units import SharedLimitUnit

#: A loss this much over another, relative to it or to the data's mean square, is as good.
_AS_GOOD = 1e-9

#: What a free setting is left where those held take all: enough for a bound with two
#: different ends and for a logarithm, and far below what a unit's own check sees.
_LEAST_ROOM = 1e-12

if TYPE_CHECKING:
    from aquakin.plant.compiled import CompiledPlant
    from aquakin.plant.plant import Plant


def settings_refused(plant: Plant | CompiledPlant, params) -> str | None:
    """Why a unit refuses the settings in the parameter vector ``params``, if one does."""
    try:
        checked_settings(plant, params)
    except ValueError as err:
        return str(err)
    return None


def within_shared_limits(
    plant: Plant | CompiledPlant, fitted: dict[str, float], params
) -> dict[str, float]:
    """The fitted values, with those past a limit they share brought within it.

    Parameters
    ----------
    plant : Plant
        The plant.
    fitted : dict[str, float]
        Each fitted parameter's value, by its plant name.
    params : array_like
        The full parameter vector they are part of, which has the settings held.

    Returns
    -------
    dict[str, float]
        ``fitted`` itself where no unit changes any.
    """
    changed: dict[str, float] = {}
    for name, unit in plant.units.items():
        if not isinstance(unit, SharedLimitUnit):
            continue
        settings = unit.flow_param_local_names()
        free = {s for s in settings if f"{name}.{s}" in fitted}
        if not free:
            continue
        values = {s: float(params[plant.parameter_index(f"{name}.{s}")]) for s in settings}
        within = unit.settings_within_shared_limit(values, free)
        changed.update({f"{name}.{s}": v for s, v in within.items() if v != values[s]})
    return {**fitted, **changed} if changed else fitted


def held_within_shared_limits(
    plant: Plant | CompiledPlant, params, free: list[str], bounds: dict | None
) -> tuple[jnp.ndarray, dict | None]:
    """Where a fit of ``free`` starts, and its bounds, when the values held must stay as given.

    A search that steps past a shared limit runs the plant with *every* setting that
    shares it brought back, the held ones too. A profile pins one of them, so its points
    would then be fits at another value than the grid's. Bounded by what the held ones
    leave, a fit of one free setting cannot step past the limit. Several free ones
    together still can.

    Parameters
    ----------
    plant : Plant
        The plant.
    params : array_like
        The full parameter vector, with the held settings and the starts.
    free : list of str
        The parameters being fitted, by their plant names.
    bounds : dict or None
        The caller's bounds (``OptimizerConfig.bounds``).

    Returns
    -------
    params : jnp.ndarray
        ``params`` with the free settings within the limits.
    bounds : dict or None
        ``bounds``, each free setting's upper end no more than the held ones leave. A
        bound whose lower end is past that is left as it is: no value of it is allowed.
    """
    fitted = {n: float(params[plant.parameter_index(n)]) for n in free}
    for name, value in within_shared_limits(plant, fitted, params).items():
        if value != fitted[name]:
            params = params.at[plant.parameter_index(name)].set(max(value, _LEAST_ROOM))
    limited = dict(bounds or {})
    for name in free:
        most = setting_limits(plant, name, fitted[name])[1]
        if most is None:
            continue
        alone = params
        for other in free:
            alone = alone.at[plant.parameter_index(other)].set(most if other == name else 0.0)
        left = max(within_shared_limits(plant, {name: most}, alone)[name], _LEAST_ROOM)
        low, high = limited.get(name) or (None, None)
        if left < (most if high is None else min(high, most)) and (low is None or low < left):
            limited[name] = (low, left)
            if params[plant.parameter_index(name)] > left:  # by a rounding
                params = params.at[plant.parameter_index(name)].set(left)
    return params, limited or bounds


def continued_within_shared_limits(plant: Plant | CompiledPlant, problem, run):
    """The multistart runner ``run``, continued once where it ends past a shared limit.

    Parameters
    ----------
    plant : Plant
        The plant fitted.
    problem : _CalibrationProblem
        The resolved problem.
    run : callable
        The multistart runner, ``run(cfg, bundle, theta0, bounds, starts=...)``.

    Returns
    -------
    callable
        A runner of the same signature. It gives the continued search where that ends
        on settings the plant can run at. Where it does not, it gives the point the
        search was continued from, if that is allowed and fits as well as what ``run``
        found, and else what ``run`` found.
    """
    n = problem.n_rate

    def params_at(theta):
        physical = problem.physical_from_theta(jnp.asarray(theta)[:n])
        return problem.p0_full.at[problem.free_indices].set(physical), physical

    def runner(cfg, bundle, theta0, opt_bounds, **options):
        found = run(cfg, bundle, theta0, opt_bounds, **options)
        params, physical = params_at(found.x)
        if settings_refused(plant, params) is None:
            return found
        fitted = dict(zip(problem.free_params, map(float, physical), strict=True))
        within = within_shared_limits(plant, fitted, params)
        if within is fitted:
            return found
        start = np.array(found.x, dtype=float)
        start[:n] = [
            to_unconstrained(within[name], transform, xp=np)
            for name, transform in zip(problem.free_params, problem.transforms, strict=True)
        ]
        again = run(cfg, bundle, theta0, opt_bounds, **{**options, "starts": [start]})
        nit = found.nit + again.nit
        if settings_refused(plant, params_at(again.x)[0]) is None:
            return again._replace(nit=nit)
        within_bounds = np.all((start >= opt_bounds[1]) & (start <= opt_bounds[2]))
        if within_bounds and settings_refused(plant, params_at(start)[0]) is None:
            # The data may tell the fractions apart no further: this point is as good.
            loss = float(bundle.value_and_grad(jnp.asarray(start))[0]) * bundle.loss_scale
            if loss <= found.fun + _AS_GOOD * max(found.fun, bundle.data_mean_square or 0.0):
                return found._replace(x=start, fun=loss, nit=nit)
        return found

    return runner
