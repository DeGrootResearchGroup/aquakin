"""Conditions that vary in time over a batch: a pH titration, a temperature ramp.

:class:`VaryingConditions` stands where a :class:`~aquakin.BatchReactor` takes its
constant conditions. It has no ``fields``: a tool that reads constant conditions
fails with a message rather than taking the first value of a record for the run.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.conditions import SpatialConditions, refuse_undeclared_conditions
from aquakin.core.time_expr import TimeExpression, compile_time_expression, is_time_expression
from aquakin.core.tracing import is_traced
from aquakin.integrate._solver import SampledCallable

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["BoundConditions", "VaryingConditions", "bind_conditions"]


class VaryingConditions:
    """A batch's operating conditions, some of them varying in time.

    Parameters
    ----------
    **fields : float, str or (t, values)
        Each condition the model declares, as

        - a number, held for the whole run;
        - an expression of time, ``T="293.15 + 0.1*t"``
          (:mod:`aquakin.core.time_expr`);
        - a record, the pair ``(t, values)`` of two arrays of one length,
          interpolated linearly. Outside its samples it holds its first and last
          value, with a warning.

        ``t`` is on the clock of the solve: the unit of ``t_span``
        (``time_unit=`` when given, else the model's own), and in a fit the unit
        of ``t_obs``.

    Examples
    --------
    >>> ramp = VaryingConditions(T="293.15 + 0.1*t", pH=([0.0, 30.0], [6.5, 9.0]))
    >>> {k: float(v[0]) for k, v in ramp.at(15.0).items()}
    {'T': 294.65, 'pH': 7.75}
    """

    varies_in_time = True
    n_locations = 1

    def __init__(self, **fields) -> None:
        self.constants: dict[str, jnp.ndarray] = {}
        self.records: dict[str, tuple[jnp.ndarray, jnp.ndarray]] = {}
        self.expressions: dict[str, TimeExpression] = {}
        self.texts: dict[str, str] = {}
        for name, value in fields.items():
            if isinstance(value, str):
                self._add_expression(name, value)
            elif isinstance(value, (tuple, list)):
                self.records[name] = _record(name, value)
            elif jnp.ndim(value) == 0:
                self.constants[name] = jnp.asarray(value, dtype=float)
            else:
                raise ValueError(
                    f"condition '{name}': give a number, an expression of time, or a record as "
                    f"the pair (t, values); got an array of shape {jnp.shape(value)}."
                )

    def _add_expression(self, name: str, text: str) -> None:
        expression = compile_time_expression(text, what=f"condition '{name}'")
        if is_time_expression(text):
            self.expressions[name], self.texts[name] = expression, text
        else:
            self.constants[name] = jnp.asarray(expression(0.0), dtype=float)

    @property
    def names(self) -> list[str]:
        """The conditions given, sorted."""
        return sorted([*self.constants, *self.records, *self.expressions])

    @property
    def fields(self) -> dict[str, jnp.ndarray]:
        """Refused: these conditions have no single value over a run."""
        raise AttributeError(
            f"the conditions {sorted([*self.records, *self.expressions])} vary in time "
            "(VaryingConditions), and this reads conditions that are constant. A BatchReactor's "
            "solve, and calibrate, profile_likelihood and fisher_information over one, take them."
        )

    def validate_required(self, required: Iterable[str]) -> None:
        """Raise ``ValueError`` unless the conditions are exactly ``required``."""
        missing = sorted(set(required) - set(self.names))
        if missing:
            raise ValueError(
                f"VaryingConditions is missing required fields: {missing}. Provided: {self.names}"
            )
        refuse_undeclared_conditions(self.names, required)

    def given_values(self) -> dict[str, jnp.ndarray]:
        """The constants and the records' values, to check for a wrong scale."""
        return {**self.constants, **{k: v for k, (_, v) in self.records.items()}}

    def at(self, t) -> dict[str, jnp.ndarray]:
        """Every condition at ``t`` (the solve's clock), shape ``(1,)`` each."""
        return _values(self, (self.constants, self.records), t)

    @property
    def structure_key(self) -> tuple:
        """What a compiled solve bakes in: the names of each kind and the expressions'
        text. The numbers are runtime arguments (:class:`BoundConditions`)."""
        texts = tuple(sorted(self.texts.items()))
        return tuple(sorted(self.constants)), tuple(sorted(self.records)), texts

    @property
    def content_key(self) -> tuple:
        """The conditions by value, for a cache of a program that bakes them in."""
        arrays = [*self.constants.items(), *((k, tv) for k, tv in self.records.items())]
        return self.structure_key, tuple(
            sorted((k, np.asarray(v, dtype=float).tobytes()) for k, v in arrays)
        )


def _record(name: str, pair) -> tuple[jnp.ndarray, jnp.ndarray]:
    if len(pair) != 2:
        raise ValueError(f"condition '{name}': a record is the pair (t, values).")
    t, values = (jnp.asarray(x, dtype=float) for x in pair)
    if t.ndim != 1 or t.shape != values.shape or t.shape[0] < 2:
        raise ValueError(
            f"condition '{name}': a record needs t and values of one length, at least 2; got "
            f"shapes {t.shape} and {values.shape}."
        )
    if not is_traced(t) and not bool(jnp.all(jnp.diff(t) > 0)):
        raise ValueError(f"condition '{name}': a record's t must be strictly ascending.")
    if not is_traced(values) and not bool(jnp.all(jnp.isfinite(values))):
        raise ValueError(f"condition '{name}': a record's values must be finite.")
    return t, values


def _values(conditions: VaryingConditions, arrays, t) -> dict[str, jnp.ndarray]:
    constants, records = arrays
    out = {k: jnp.reshape(v, (1,)) for k, v in constants.items()}
    out |= {k: jnp.interp(t, ts, vs)[None] for k, (ts, vs) in records.items()}
    out |= {k: jnp.reshape(f(t), (1,)) for k, f in conditions.expressions.items()}
    return out


class BoundConditions(NamedTuple):
    """Conditions as a solve on a clock reads them, constant or varying.

    Attributes
    ----------
    arrays : pytree
        The numbers, a runtime argument of the compiled solve.
    key : tuple
        What the solve compiles in besides them.
    cond_fn : callable
        ``cond_fn(arrays) -> f(t)``, ``f`` giving the condition arrays at the
        native time ``t``; a :class:`~aquakin.integrate._solver.SampledCallable`
        where steps must land on samples or switches.
    varying : bool
        Whether they vary in time.
    """

    arrays: Any
    key: tuple
    cond_fn: Callable
    varying: bool

    def on_grid(self, ts) -> tuple:
        """``(grid, fields)``: the conditions at the times ``ts``, for a check
        that interpolates them."""
        if not self.varying:
            return [0.0], self.arrays
        read = self.cond_fn(self.arrays)
        return ts, {k: v[:, 0] for k, v in jax.vmap(read)(jnp.asarray(ts, float)).items()}


def bind_conditions(
    conditions: SpatialConditions | VaryingConditions, time_factor: float = 1.0
) -> BoundConditions:
    """``conditions`` for a solve whose clock has ``time_factor`` native units.

    Parameters
    ----------
    conditions : SpatialConditions or VaryingConditions
    time_factor : float
        Native time units per unit of the clock the conditions are written on.

    Returns
    -------
    BoundConditions
    """
    if not isinstance(conditions, VaryingConditions):
        return BoundConditions(conditions.fields, (), lambda arrays: lambda t: arrays, False)
    factor = float(time_factor)

    def cond_fn(arrays):
        _, records = arrays
        times = [ts for ts, _ in records.values()]
        times += [f.switch_times() for f in conditions.expressions.values()]

        def read(t):
            return _values(conditions, arrays, t / factor)

        times = [ts for ts in times if ts.shape[0]]
        if not times:
            return read
        return SampledCallable(read, jnp.sort(jnp.concatenate(times)) * factor)

    arrays = (conditions.constants, conditions.records)
    return BoundConditions(arrays, ("varying", factor, conditions.structure_key), cond_fn, True)


def outside_records(conditions, t0: float, t1: float) -> Mapping[str, tuple[float, float]]:
    """The records that do not cover ``(t0, t1)`` (their own clock), with their span."""
    if not isinstance(conditions, VaryingConditions):
        return {}
    tol = 1e-9 * max(1.0, abs(t1 - t0))
    # Read on the host: indexing a jax array under a trace gives a traced value.
    spans = {
        k: (float(np.asarray(ts)[0]), float(np.asarray(ts)[-1]))
        for k, (ts, _) in conditions.records.items()
        if not is_traced(ts)
    }
    return {k: (a, b) for k, (a, b) in spans.items() if a > t0 + tol or b < t1 - tol}
