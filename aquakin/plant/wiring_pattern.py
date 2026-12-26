"""Which states of a plant can move which others through its streams and signals.

:func:`wiring_pattern` reads the answer from the structure of one stream sweep,
with every value unknown, so it holds at every time, flow, feed and parameter. A
probe of the Jacobian at a sample state cannot give it: a flow that is zero there
(a pump scheduled to start later, a bypass below its threshold, a tank below its
overflow level) hides every coupling it carries, and a coloured backward pass
built without them returns a wrong gradient (#2050).

The plant's right-hand side cannot be traced whole for this: it solves for the
recycle streams, and through a linear solve everything depends on everything.
One sweep with the recycle streams given as inputs holds no solve. Its pattern
says what the derivatives and the recycles leaving the sweep read, from the state
and from the recycles entering it; following the recycles round their loops until
nothing new is reached gives the couplings of the solved plant.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.jacobian_pattern import jacobian_pattern
from aquakin.plant.coupling import CouplingAware
from aquakin.plant.streams import Stream, make_scalars
from aquakin.plant.unit_sweep import collect_sweep, state_derivatives

if TYPE_CHECKING:
    from aquakin.plant.plant import Plant


def wiring_pattern(plant: Plant) -> np.ndarray:
    """The plant's Jacobian entries that its streams and signals can create.

    Parameters
    ----------
    plant : Plant
        The plant, complete enough to solve.

    Returns
    -------
    np.ndarray
        Boolean ``(n, n)``: entry ``(i, j)`` is true when the derivative of state
        ``i`` can depend on state ``j`` through another unit, a recycle or a
        signal. The block of a unit's own states holds only what returns to it
        through a recycle, unless the unit declares no pattern of its own
        (:class:`~aquakin.plant.coupling.CouplingAware`): then it is all there.
    """
    params = plant._coerce_params(plant.default_parameters())  # builds the layout
    y = plant.initial_state()
    recycles, models, influents = _stream_shapes(plant, y, params)

    def sweep(state_and_recycles, influents, params, t):
        y, recycles = state_and_recycles
        return _one_sweep(plant, t, y, recycles, models, influents, params)

    traced = jacobian_pattern(sweep, (y, recycles), influents, params, jnp.asarray(0.0)).pattern
    n = y.shape[0]
    direct, from_recycle = traced[:n, :n].copy(), traced[:n, n:]
    to_recycle, round_again = traced[n:, :n], traced[n:, n:]
    for name, unit in plant.units.items():
        if isinstance(unit, CouplingAware):
            offset, size = plant._state_layout.get(name, (0, 0))
            direct[offset : offset + size, offset : offset + size] = False
    return direct | _through(from_recycle, _reach(round_again), to_recycle)


def _stream_shapes(plant: Plant, y, params) -> tuple[list, list, dict]:
    """The recycle streams and their models, and the influent streams, as the
    trace's unknowns: zeros of their shapes, with ``None`` for a temperature a
    stream does not carry. Each stream is ``(Q, C, T)``. Nothing is computed."""
    models = []

    def streams(t, y, params):
        states = plant._split_state(y)
        signals = plant._compute_signals(t, states, params)
        outputs, influents = plant._resolve_streams(t, states, params, signals=signals)
        recycles = [outputs[key] for key in plant._recycle_keys]
        models[:] = [s.model for s in recycles]
        feeds = {name: _arrays(influents[(None, name)]) for name in plant.influents}
        return [_arrays(s) for s in recycles], feeds

    shapes = jax.eval_shape(streams, jnp.asarray(0.0), y, params)
    recycles, influents = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), shapes)
    return recycles, models, influents


def _arrays(stream: Stream) -> tuple:
    return stream.Q, stream.C, stream.scalars.get("T")


def _one_sweep(plant: Plant, t, y, recycles, models, influents, params) -> tuple:
    """The plant's state derivative with its recycle streams given, and the same
    streams as this sweep leaves them."""

    def stream(arrays, model):
        Q, C, T = arrays
        return Stream(Q=Q, C=C, model=model, scalars=make_scalars(T=T))

    states = plant._split_state(y)
    signals = plant._compute_signals(t, states, params)
    feeds: dict[tuple[str | None, str], Stream] = {
        (None, k): stream(v, plant.influents[k].model) for k, v in influents.items()
    }
    given = {
        key: stream(arrays, model)
        for key, arrays, model in zip(plant._recycle_keys, recycles, models, strict=True)
    }
    outputs = plant._sweep_outputs(t, states, feeds, given, params, passes=1, signals=signals)
    # A unit reads the recycle it was given, which the loop below traces back.
    inputs = collect_sweep(plant, {**outputs, **given}, feeds, signals, states, params)
    left = [_arrays(outputs[key]) for key in plant._recycle_keys]
    return state_derivatives(plant, t, states, inputs, params), left


def _reach(step: np.ndarray) -> np.ndarray:
    """What can be reached from each entry in any number of ``step``, none included."""
    reach = step | np.eye(step.shape[0], dtype=bool)
    while True:
        further = _through(reach, reach)
        if np.array_equal(further, reach):
            return reach
        reach = further


def _through(*patterns: np.ndarray) -> np.ndarray:
    """The pattern of the product of matrices with these patterns."""
    out = patterns[0]
    for pattern in patterns[1:]:
        out = (out.astype(np.float32) @ pattern.astype(np.float32)) > 0
    return out
