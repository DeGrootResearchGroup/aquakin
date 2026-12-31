"""Whether what a plant is solved with can be read as numbers now.

The checks before a solve, and the probes its coloured Jacobian is found with, read
values: they compare two flow maps, or find an eigenvalue. Inside ``jax.jit`` or
``jax.grad`` that takes two things. Every value they use has to be concrete, which
:func:`is_concrete` says, and they have to be worked out
within :func:`~aquakin.core.tracing.outside_trace`, since JAX traces an operation on
constants there too.
"""

from __future__ import annotations

from aquakin.core.tracing import is_traced
from aquakin.plant.derived import Same, snapshot, unit_snapshot


def holds_tracer(record) -> bool:
    """Whether a snapshot (:func:`~aquakin.plant.derived.snapshot`) was taken of a
    setting that is traced."""
    if isinstance(record, Same):
        return is_traced(record.obj)
    return isinstance(record, tuple) and any(holds_tracer(item) for item in record)


def is_concrete(plant, *values) -> bool:
    """Whether none of ``values``, nor any unit or influent of ``plant``, is traced.

    Parameters
    ----------
    plant : Plant or CompiledPlant
        The plant the values are used with.
    *values : array_like
        The parameters, the state, and whatever else the caller reads.

    Returns
    -------
    bool
        ``True`` when all of them can be read as numbers, inside a trace too.
    """
    if is_traced(*values):
        return False
    return not (
        any(holds_tracer(unit_snapshot(unit)) for unit in plant.units.values())
        or any(holds_tracer(snapshot(series)) for series in plant.influents.values())
    )
