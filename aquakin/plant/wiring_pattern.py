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
from aquakin.plant.addressing import default_parameters, initial_state
from aquakin.plant.coupling import CouplingAware
from aquakin.plant.layout import on_structure
from aquakin.plant.streams import Stream, make_scalars
from aquakin.plant.unit_sweep import collect_sweep, state_derivatives

if TYPE_CHECKING:
    from aquakin.plant.compiled import CompiledPlant
    from aquakin.plant.plant import Plant


@on_structure
def wiring_pattern(plant: Plant | CompiledPlant) -> np.ndarray:
    """The plant's Jacobian entries that its streams and signals can create.

    Parameters
    ----------
    plant : Plant or CompiledPlant
        The plant, complete enough to solve.

    Returns
    -------
    np.ndarray
        Boolean ``(n, n)``: entry ``(i, j)`` is true when the derivative of state
        ``i`` can depend on state ``j`` through a stream or a signal, whether
        ``j`` is another unit's or the unit's own (its recycle, a controller that
        measures it, an interface that reads its pH). What a unit's ``rhs`` reads
        of its state directly is left to the unit to declare
        (:class:`~aquakin.plant.coupling.CouplingAware`), and is in the pattern
        when it declares none.
    """
    params = plant._coerce_params(default_parameters(plant))  # builds the layout
    y = initial_state(plant)
    recycles, models, influents = _stream_shapes(plant, y, params)

    def sweep(given, influents, params, t):
        own, y, recycles = given
        return _one_sweep(plant, t, own, y, recycles, models, influents, params)

    t = jnp.asarray(0.0)
    traced = jacobian_pattern(sweep, (y, y, recycles), influents, params, t).pattern
    n = y.shape[0]
    own, via_streams, from_recycle = (
        traced[:n, :n].copy(),
        traced[:n, n : 2 * n],
        traced[:n, 2 * n :],
    )
    to_recycle, round_again = traced[n:, n : 2 * n], traced[n:, 2 * n :]
    for name, unit in plant.units.items():
        if isinstance(unit, CouplingAware):
            offset, size = plant._state_layout.get(name, (0, 0))
            own[offset : offset + size, offset : offset + size] = False
    return own | via_streams | _through(from_recycle, _reach(round_again), to_recycle)


def _stream_shapes(plant: Plant | CompiledPlant, y, params) -> tuple[list, list, dict]:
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


def _one_sweep(
    plant: Plant | CompiledPlant, t, own, y, recycles, models, influents, params
) -> tuple:
    """The plant's state derivative with its recycle streams given, and the same
    streams as this sweep leaves them. Each unit's ``rhs`` is given its state from
    ``own``; every stream and signal is computed from ``y``, the same state, so the
    trace tells the two apart."""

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
    return state_derivatives(plant, t, plant._split_state(own), inputs, params), left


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
