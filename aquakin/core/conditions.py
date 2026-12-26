"""Spatially varying condition fields (pH, temperature, etc.)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import ClassVar

import jax.numpy as jnp

from aquakin.core.hints import did_you_mean
from aquakin.core.temperature import refuse_temperature_on_other_scale
from aquakin.utils.unit_convert import temperature_scale


def refuse_undeclared_conditions(
    provided: Iterable[str], required: Iterable[str], owner: str = ""
) -> None:
    """Refuse a condition a model does not declare.

    No rate reads such a condition, so a misspelt name, or a field the model
    computes from its state (``pH`` under ``speciation:``, which overwrites a
    supplied value), would be accepted and do nothing. Every place that takes
    conditions for a model (a reactor's :class:`SpatialConditions`, a plant
    unit's ``conditions``) checks them here, so they refuse alike.

    Parameters
    ----------
    provided : iterable of str
        The condition names given.
    required : iterable of str
        The model's ``conditions_required``: the only names allowed.
    owner : str, optional
        What the conditions belong to (``"CSTRUnit 'tank'"``), prefixed to the
        message; empty for none.

    Raises
    ------
    ValueError
        If a name in ``provided`` is not in ``required``.

    Examples
    --------
    >>> refuse_undeclared_conditions(["T"], ["T", "pH"])
    >>> refuse_undeclared_conditions(["T", "ph"], ["T", "pH"])
    Traceback (most recent call last):
    ...
    ValueError: Condition field(s) ['ph'] are not declared by the model, ...
    """
    required = set(required)
    unread = sorted(set(provided) - required)
    if unread:
        hint = did_you_mean(unread[0], required) if len(unread) == 1 else ""
        prefix = f"{owner}: " if owner else ""
        raise ValueError(
            f"{prefix}Condition field(s) {unread} are not declared by the model, so no rate "
            f"reads them; it declares {sorted(required)}.{hint} A field the model "
            "computes from its state (pH under speciation:) cannot be set."
        )


@dataclass
class SpatialConditions:
    """
    Container for spatially varying condition fields.

    Each entry in ``fields`` is a JAX array of shape ``(n_locations,)`` giving
    the value of that field at each spatial location. Reactors index into
    these arrays with ``loc_idx`` at runtime.

    Attributes
    ----------
    fields : dict[str, jnp.ndarray]
        Mapping from field name (e.g. ``"pH"``) to a 1-D JAX array.
    """

    fields: dict[str, jnp.ndarray] = field(default_factory=dict)
    varies_in_time: ClassVar[bool] = False

    def __post_init__(self) -> None:
        normalised: dict[str, jnp.ndarray] = {}
        n_locations: int | None = None
        for name, value in self.fields.items():
            arr = jnp.asarray(value)
            if arr.ndim == 0:
                arr = arr[None]
            elif arr.ndim != 1:
                raise ValueError(f"Condition field '{name}' must be 1-D, got shape {arr.shape}")
            if n_locations is None:
                n_locations = int(arr.shape[0])
            elif int(arr.shape[0]) != n_locations:
                raise ValueError(
                    f"Condition field '{name}' has length {arr.shape[0]}, expected {n_locations}"
                )
            normalised[name] = arr
        self.fields = normalised

    @property
    def n_locations(self) -> int:
        """Number of spatial locations represented."""
        if not self.fields:
            return 0
        return int(next(iter(self.fields.values())).shape[0])

    def given_values(self) -> dict[str, jnp.ndarray]:
        """The values given, by field, to check for a wrong scale."""
        return self.fields

    @classmethod
    def uniform(cls, n_locations: int = 1, **kwargs: float) -> SpatialConditions:
        """
        Build a spatially homogeneous ``SpatialConditions`` object.

        Parameters
        ----------
        n_locations : int, optional
            Number of spatial locations (default 1). Must be at least 1; the
            default suits a 0-D batch reactor, so a batch user writes
            ``SpatialConditions.uniform(pH=7.5, T=293.15)``. For the 0-D case the
            :class:`OperatingConditions` alias reads more naturally still.
        **kwargs : float
            Field name -> scalar value. The scalar is broadcast to
            ``(n_locations,)``.

        Returns
        -------
        SpatialConditions
        """
        if n_locations < 1:
            raise ValueError(f"n_locations must be >= 1, got {n_locations}")
        # Broadcast (don't ``float()``-coerce) so a *traced* condition value -- a
        # user differentiating a solve w.r.t. pH/T -- flows through instead of
        # raising a ConcretizationTypeError. Identity for a concrete value.
        fields = {
            name: jnp.broadcast_to(jnp.asarray(value), (n_locations,))
            for name, value in kwargs.items()
        }
        return cls(fields=fields)

    def with_(self, **kwargs: float) -> SpatialConditions:
        """Return a copy with some of its fields overridden.

        The common edit-from-defaults pattern: start from
        ``model.default_conditions()`` and change only what differs, e.g.::

            conditions = model.default_conditions().with_(T=283.15)   # cold

        Scalar overrides are broadcast to this object's location count (so the
        result keeps the same ``n_locations``); a length-``n_locations`` array
        override is used as-is. Fields not named are carried over unchanged. The
        original is not modified. Only fields this object already carries can be
        overridden: a misspelt name would otherwise add a field no rate reads and
        leave the intended one at its default.

        Parameters
        ----------
        **kwargs : float or array-like
            Field name -> new value (scalar, broadcast to ``n_locations``, or a
            length-``n_locations`` array).

        Returns
        -------
        SpatialConditions
            A new ``SpatialConditions`` (always the base type, so it stays valid
            for every reactor) with the merged fields.

        Raises
        ------
        ValueError
            If a name is not one of this object's fields (build a set with new
            fields with :meth:`uniform`).
        """
        undeclared = sorted(name for name in kwargs if name not in self.fields)
        if undeclared:
            hint = did_you_mean(undeclared[0], self.fields) if len(undeclared) == 1 else ""
            raise ValueError(
                f"with_() got undeclared condition field(s) {undeclared}; the declared "
                f"fields are {sorted(self.fields)}.{hint} To add a field, build the "
                "conditions with SpatialConditions.uniform(...)."
            )
        n = self.n_locations or 1
        merged = dict(self.fields)
        for name, value in kwargs.items():
            arr = jnp.asarray(value)
            # Broadcast a scalar rather than ``float()``-coercing it, so a traced
            # override (a gradient w.r.t. a condition) is not concretized.
            merged[name] = jnp.broadcast_to(arr, (n,)) if arr.ndim == 0 else arr
        return SpatialConditions(fields=merged)

    def validate_required(self, required: Iterable[str]) -> None:
        """
        Raise ``ValueError`` unless the fields are exactly the ``required`` ones.

        A field the model does not declare is refused as well as a missing one,
        for the reason :meth:`with_` refuses one: no rate reads it, so a
        misspelt name, or a field the model computes from its state (``pH``
        under ``speciation:``, which overwrites a supplied value), would be
        accepted and do nothing.

        Parameters
        ----------
        required : iterable of str
            Field names that must be present, and the only ones allowed: a
            model's ``conditions_required``.

        Raises
        ------
        ValueError
            If a required field is missing, or a field is not one of them.
        """
        required = set(required)
        provided = set(self.fields.keys())
        missing = sorted(required - provided)
        if missing:
            raise ValueError(
                f"SpatialConditions is missing required fields: {missing}. "
                f"Provided: {sorted(provided)}"
            )
        refuse_undeclared_conditions(provided, required)


class OperatingConditions(SpatialConditions):
    """Operating conditions for the 0-D (single stirred tank) case.

    A single stirred tank has no spatial extent, so the spatially-varying
    :class:`SpatialConditions` (with its ``n_locations`` array model) reads as
    over-machinery for the most basic setup. ``OperatingConditions`` is the same
    object specialised to one location, constructed directly from scalar field
    values::

        conditions = aquakin.OperatingConditions(pH=7.5, T=293.15)

    It **is** a :class:`SpatialConditions` (one location), so it works unchanged
    in every reactor; for a spatially varying PFR/CFD case use
    :class:`SpatialConditions` (or :meth:`SpatialConditions.uniform`) directly.
    To start from a model's declared defaults instead, use
    ``model.default_conditions()`` and :meth:`SpatialConditions.with_` to edit.

    Parameters
    ----------
    **kwargs : float
        Condition field name (e.g. ``pH``, ``T``) -> scalar value.
    """

    def __init__(self, **kwargs: float) -> None:
        # ``jnp.asarray(value)`` (not ``float(value)``) so a traced condition --
        # a gradient w.r.t. an operating condition -- flows through rather than
        # raising a ConcretizationTypeError. Identity for a concrete value.
        super().__init__(fields={name: jnp.asarray(value) for name, value in kwargs.items()})


def refuse_conditions_on_other_scale(
    condition_units: Mapping[str, str], fields: Mapping, owner: str = ""
) -> None:
    """Refuse a temperature condition given on the other scale from its declared one.

    Every condition whose declared ``units`` name a temperature scale (``K``,
    ``degC``, read by :func:`~aquakin.utils.unit_convert.temperature_scale`) is
    checked with :func:`refuse_temperature_on_other_scale`; a condition that
    declares no unit is not.

    Parameters
    ----------
    condition_units : mapping of str to str
        The model's ``condition_units``.
    fields : mapping of str to array-like
        The condition values given (a :class:`SpatialConditions`' ``fields``,
        or a unit's ``conditions``).
    owner : str, optional
        What the conditions belong to, prefixed to the message.

    Raises
    ------
    ValueError
        If a temperature condition reads as the other scale.
    """
    for name, units in condition_units.items():
        scale = temperature_scale(units)
        if scale is not None and name in fields:
            what = f"condition '{name}' (declared {units!r})"
            refuse_temperature_on_other_scale(
                fields[name], scale, what=f"{owner}: {what}" if owner else f"C{what[1:]}"
            )
