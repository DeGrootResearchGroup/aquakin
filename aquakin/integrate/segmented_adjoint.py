"""The stable discrete adjoint of a solve with time events.

:func:`~aquakin.esdirk_adjoint_solve` differentiates one smooth solve. A run
with scheduled resets (a dose, a decant) is a chain of them: segment ``k`` starts
from the reset of segment ``k - 1``'s end, so its adjoint is the segments'
adjoints in reverse order, with the transposed derivative of each reset between.

The chain is one ``custom_vjp`` rather than one per segment, for two reasons:

- **Memory.** A segment's saved trajectory is a buffer of ``max_steps`` steps
  (times the stages), allocated in full. The forward pass keeps only each
  segment's start, and the backward pass solves a segment again when it reaches
  it, so one buffer is alive at a time whatever the number of events. The cost
  is one more forward solve per gradient.
- **Compile time.** The segments run in one ``lax.scan``, so the stiff solve is
  compiled once and not once per event.

Event times are static. The derivative by a time is not available here and is
never returned as zero: :class:`~aquakin.Event` holds its times as floats and
refuses a traced one.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp

from aquakin.integrate._solver import validate_t_eval
from aquakin.integrate.discrete_adjoint import _adjoint_sweep, _esdirk_problem, _EsdirkOptions
from aquakin.integrate.events import Event, TimeSchedule, apply_resets

__all__ = ["refuse_undifferentiable_events", "segmented_adjoint_solve"]


def refuse_undifferentiable_events(events: Sequence[Event], what: str) -> None:
    """Refuse the events a differentiated solve cannot take.

    Parameters
    ----------
    events : sequence of Event
    what : str
        What differentiates the solve, for the message (``"calibrate"``).

    Raises
    ------
    ValueError
        For a state event (``cond_fn``), whose firing times and number follow the
        parameters, and for a terminal one, after which there is nothing to compare
        with data.
    """
    for i, ev in enumerate(events):
        name = ev.name or f"event{i}"
        if not ev.is_time_event:
            raise ValueError(
                f"{what} cannot take the state event '{name}' (cond_fn=): when and how often it "
                "fires depends on the parameters, and the solve has no derivative through that. "
                "Give the times the intervention was made (Dose(at=...) or Event(at_times=...)); "
                "a forward solve with the state event records them in solution.events_log."
            )
        if ev.terminal:
            raise ValueError(
                f"{what} cannot take the terminal event '{name}': the solve stops there, so "
                "later observations have no prediction. End t_obs there instead."
            )


def segmented_adjoint_solve(
    rhs: Callable,
    y0: jnp.ndarray,
    params: jnp.ndarray,
    t_span: tuple[float, float],
    t_eval: jnp.ndarray | None,
    events: Sequence[Event],
    **options,
) -> jnp.ndarray:
    """States of a solve with time events, carrying the stable discrete adjoint.

    Parameters
    ----------
    rhs : callable
        ``rhs(t, y, params)``.
    y0 : jnp.ndarray
        Initial state, shape ``(n,)``.
    params : jnp.ndarray
        Parameter vector, which each event's ``apply(t, y, params)`` also gets.
    t_span : (float, float)
        Concrete ends of the solve.
    t_eval : jnp.ndarray or None
        Save times; ``None`` gives the final state. A save time at an event has the
        state before its reset, as every event solve reports it.
    events : sequence of Event
        Time events only, in the time of ``rhs``.
    **options
        As :func:`~aquakin.esdirk_adjoint_solve`. The time is always carried in the
        state, so ``time_dependent`` is not an option.

    Returns
    -------
    jnp.ndarray
        ``(len(t_eval), n)``, or ``(n,)`` without ``t_eval``; differentiable in
        reverse mode with respect to ``y0`` and ``params``.
    """
    refuse_undifferentiable_events(events, "The stable discrete adjoint")
    t0, t1 = float(t_span[0]), float(t_span[1])
    schedule = TimeSchedule.of(events, t0, t1)
    n = y0.shape[0]
    if t_eval is not None:
        validate_t_eval(jnp.asarray(t_eval), t0, t1)
    times = jnp.asarray([t1] if t_eval is None else t_eval, dtype=float)
    forward, step_adjoint, _ = _esdirk_problem(
        rhs, y0, (t0, t1), _EsdirkOptions(**options, time_dependent=True)
    )
    seg = _Segments(forward, step_adjoint, schedule, times, n)

    @jax.custom_vjp
    def solve(y0_, params_):
        return seg.forward_pass(y0_, params_)[0]

    def solve_fwd(y0_, params_):
        out, starts, ends = seg.forward_pass(y0_, params_)
        return out, (y0_, params_, starts, ends)

    solve.defvjp(solve_fwd, seg.backward_pass)
    out = solve(y0, params)
    return out[0] if t_eval is None else out


@dataclasses.dataclass(frozen=True, eq=False)
class _Segments:
    """The passes of :func:`segmented_adjoint_solve` over its segments.

    ``solve`` is the forward solve of the time-carrying field and ``step_adjoint``
    its per-step adjoint, both from ``_esdirk_problem``; ``times`` the save times;
    ``n`` the size of the state without the time.
    """

    solve: Any
    step_adjoint: Callable
    schedule: TimeSchedule
    times: jnp.ndarray
    n: int

    def spans(self):
        """``(t0, t1)`` of every segment, two arrays ``(n_segments,)``."""
        edges = jnp.asarray(self.schedule.edges)
        return edges[:-1], edges[1:]

    def owned(self):
        """Which segment reports each save time, ``(n_segments, n_obs)``: the first
        whose end it does not pass; a time at the start of the solve belongs to
        none, since it reports ``y0``."""
        tol, (_, ends) = self.schedule.tol, self.spans()
        reached = self.times[None, :] <= ends[:, None] + tol
        before = jnp.concatenate([(self.times <= self.schedule.edges[0] + tol)[None], reached[:-1]])
        return reached & ~before

    def reset(self, k, y, params):
        """The state segment ``k`` starts from, given the last one's end (``y0``
        for the first). One branch per segment, so ``apply`` gets its time as a
        plain float, as in every event solve."""
        branches = [
            lambda y, p, t=t, due=tuple(due): apply_resets(due, t, y, p)[0]
            for t, due in zip(self.schedule.edges[:-1], self.schedule.firing, strict=True)
        ]
        return jax.lax.switch(k, branches, y, params)

    def run(self, y_start, params, t0, t1, *, stages: bool):
        """One segment's saved trajectory, landing on its save times and its end."""
        solve = dataclasses.replace(self.solve, t_span=(t0, t1))
        if not stages:
            solve = dataclasses.replace(solve, save_stages=False, save_step_starts=False)
        grid = jnp.append(jnp.clip(self.times, t0, t1), t1)
        return solve.run(jnp.append(y_start, t0), params, grid)

    def forward_pass(self, y0, params):
        """``(states at the save times, each segment's start, each one's end)``."""
        n = self.n

        def step(y_end, xs):
            k, t0, t1 = xs
            start = self.reset(k, y_end, params)
            rows = self.run(start, params, t0, t1, stages=False).observed()[:, :n]
            return rows[-1], (start, y_end, rows[:-1])

        t0s, t1s = self.spans()
        _, (starts, ends, rows) = jax.lax.scan(step, y0, (jnp.arange(t0s.shape[0]), t0s, t1s))
        owned = self.owned()
        out = jnp.sum(jnp.where(owned[:, :, None], rows, 0.0), axis=0)
        return jnp.where(owned.any(axis=0)[:, None], out, y0), starts, ends

    def backward_pass(self, residuals, ybar):
        """Cotangents of ``(y0, params)`` from those of the reported states."""
        y0, params, starts, ends = residuals
        owned = self.owned()

        def step(carry, xs):
            lam, pbar = carry  # lam: the cotangent of this segment's end
            k, t0, t1, start, before, own = xs
            traj = self.run(start, params, t0, t1, stages=True)
            bars = jnp.concatenate([jnp.where(own[:, None], ybar, 0.0), lam[None]])
            # The time carried in the state is set at every start, so its
            # cotangent goes no further.
            bars = jnp.pad(bars, ((0, 0), (0, 1)))
            zero = jnp.zeros((self.n + 1,), ybar.dtype)
            lam0, dparams, _ = _adjoint_sweep(traj, self.step_adjoint, t0, zero, ybar=bars)
            _, pull = jax.vjp(lambda y, p: self.reset(k, y, p), before, params)
            lam_before, dreset = pull(lam0[: self.n])
            return (lam_before, pbar + dparams + dreset), None

        t0s, t1s = self.spans()
        xs = (jnp.arange(t0s.shape[0]), t0s, t1s, starts, ends, owned)
        (lam, pbar), _ = jax.lax.scan(
            step, (jnp.zeros_like(y0), jnp.zeros_like(params)), xs, reverse=True
        )
        at_start = ~owned.any(axis=0)
        return lam + jnp.sum(jnp.where(at_start[:, None], ybar, 0.0), axis=0), pbar
