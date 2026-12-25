"""The reactors' check for a mineral that had no solid to grow on.

Each reactor hands its returned states here, and
:mod:`aquakin.core.absent_minerals` decides. A batch, a plug-flow reactor and a
particle track have one composition at a time, so their right-hand side is the
reaction alone (:func:`check_local`); a biofilm and an axial-flow reactor pass
the right-hand side of their whole profile (:func:`check_profile`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import jax.numpy as jnp

from aquakin.core.absent_minerals import (
    absent_minerals,
    contiguous,
    growth_probe,
    solid_entries,
    warn_absent_minerals,
)
from aquakin.integrate._cache import cached_jitted_solver

if TYPE_CHECKING:
    from aquakin.core.model import CompiledModel


def check_local(
    what: str,
    model: CompiledModel,
    t,
    C,
    params,
    grid,
    fields: Mapping[str, jnp.ndarray],
    axis: str = "t",
) -> None:
    """Warn of a mineral absent from a single composition that would grow.

    Parameters
    ----------
    what : str
        The result, as the message names it.
    model : CompiledModel
    t : array-like
        Where each state was saved, shape ``(n,)``.
    C : array-like
        The compositions, shape ``(n, n_species)``.
    params : array-like
    grid : array-like
        Where the condition fields are given, shape ``(k,)``; one point for
        constant conditions.
    fields : mapping
        Each condition field on ``grid``, shape ``(k,)``.
    axis : str
        The name of the coordinate ``t``.
    """
    entries = solid_entries(model, contiguous(model, [""]))
    if not entries:
        return

    def probe():
        def rhs(t, y, args):
            p, grid, fields = args
            at = {k: jnp.interp(t, grid, v)[None] for k, v in fields.items()}
            return model.dCdt(y, p, at, 0)

        return cached_jitted_solver(
            ("absent_minerals", id(model)), lambda: growth_probe(rhs, entries), model
        )

    args = (params, jnp.asarray(grid), dict(fields))
    found = absent_minerals(entries, t, C, args, probe)
    warn_absent_minerals(what, found, model.time_unit, axis)


def check_profile(
    what: str,
    model: CompiledModel,
    t,
    profiles,
    args,
    rhs: Callable,
    where: Sequence[str],
    cached: Callable[[Callable], Callable],
) -> None:
    """Warn of a mineral absent from a whole profile that would grow in it.

    Parameters
    ----------
    what, model, t
        As for :func:`check_local`.
    profiles : array-like
        The profiles, shape ``(n, places, n_species)``.
    args : pytree
        Passed to ``rhs``.
    rhs : callable
        ``rhs(t, profile, args) -> dprofile/dt``, shape ``(places, n_species)``.
    where : sequence of str
        The places' names.
    cached : callable
        ``cached(build)``: the reactor's compiled probe, from its cache or by
        calling ``build()``.
    """
    n = model.n_species
    entries = solid_entries(model, contiguous(model, where))
    if not entries:
        return
    shape = (len(where), n)

    def flat(t, y, args):
        return rhs(t, y.reshape(shape), args).reshape(-1)

    def probe():
        return cached(lambda: growth_probe(flat, entries))

    states = jnp.asarray(profiles).reshape(-1, len(where) * n)
    warn_absent_minerals(what, absent_minerals(entries, t, states, args, probe), model.time_unit)
