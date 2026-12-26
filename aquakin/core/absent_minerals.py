"""Finding a mineral a solve could not form because there was none to grow on.

A kinetic mineral precipitates in proportion to the solid already present
(:mod:`aquakin.core.mineral_seeds`), so a state with none of it keeps none,
however supersaturated the water is: a steady state converges and a solve
finishes with the metal still dissolved. This module tells that apart from a
mineral that is rightly absent.

**The test.** At a returned state, put a trace of the solid (its default
concentration, the model's own seed) in each place in turn and evaluate the
right-hand side. The rates the solid entries then change at, per unit of trace,
are a matrix ``G``: reaction on the diagonal, transport between places off it. A
trace grows when the largest real part of ``G``'s eigenvalues is positive. This
is the whole system's answer. A mineral can be supersaturated in one tank and
still dissolve faster elsewhere on its way round the recycle, and then no
eigenvalue is positive and its absence is right.

A state that receives the solid from outside (a feed or a reagent that carries
it) is not reported: the solid there grows from what arrives.

The solver's round-off can also start a mineral that the state has none of, so
"absent" means below :data:`ABSENT_FRACTION` of the seed rather than exactly 0.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.mineral_seeds import precipitation_use, seeded_solids
from aquakin.core.tracing import is_traced
from aquakin.utils.user_frames import USER_CALL_SKIP

if TYPE_CHECKING:
    from aquakin.core.model import CompiledModel

#: A solid is absent below this fraction of its seed: a seed that has dissolved
#: leaves round-off (some 1e-14 mol/m3 of iron solids seeded at 1e-6), where a
#: seed on its way to growing is still far above it.
ABSENT_FRACTION = 1e-6

#: A trace grows only when its rate exceeds this fraction of the largest entry
#: of ``G``, so round-off in the eigenvalues of a mineral at its solubility
#: limit is not read as growth.
GROWTH_RTOL = 1e-6

#: A mineral is reported only where its reactants could make this many seeds of
#: it. The iron a dissolved seed leaves behind can be supersaturated and still
#: make nothing worth the name, so a plant without iron stays quiet.
WORTHWHILE_SEEDS = 10.0

#: The most saved states of one solve that are checked, spread evenly and
#: always including the first and the last.
MAX_STATES = 50


#: ``locate(species)`` -> the ``(place, position)`` pairs of a species in a state.
Locate = Callable[[str], list[tuple[str, int]]]


class AbsentMineralWarning(UserWarning):
    """A returned state has none of a mineral that a trace would grow into, so
    what it would have precipitated is still dissolved."""


@dataclass(frozen=True)
class SolidEntries:
    """Where one solid sits in a flat state.

    Attributes
    ----------
    solid : str
        The species.
    seed : float
        The trace put there, the model's default concentration of it.
    units : str
        Its concentration unit.
    index : tuple of int
        Its positions in the flat state.
    where : tuple of str
        Each position's place, as a message names it (``""`` for a single one).
    pools : tuple
        For each species its precipitation consumes, the
        ``(positions, amount of solid per unit)`` of everything that holds it.
    """

    solid: str
    seed: float
    units: str
    index: tuple[int, ...]
    where: tuple[str, ...]
    pools: tuple


@dataclass(frozen=True)
class AbsentMineral:
    """A solid that is absent where a trace of it would grow.

    Attributes
    ----------
    entries : SolidEntries
    t : float
        Where along the solve (a time, or an axial position).
    rate : float
        The trace's growth rate there.
    where : str
        The place it would grow fastest in.
    """

    entries: SolidEntries
    t: float
    rate: float
    where: str


def solid_entries(model: CompiledModel, locate: Locate) -> list[SolidEntries]:
    """The seeded solids of ``model`` in a flat state.

    Parameters
    ----------
    model : CompiledModel
    locate : callable
        ``locate(species)`` -> its ``(place, position)`` pairs in the state.

    Returns
    -------
    list of SolidEntries
        One per solid of :func:`~aquakin.core.mineral_seeds.seeded_solids` that
        the state holds and whose default, the trace it is tested with, is not 0.
    """
    solids = seeded_solids(model)
    if not solids:
        return []
    defaults = np.asarray(model.default_concentrations())
    out = []
    for solid in solids:
        seed = float(defaults[model.species_index[solid]])
        places = locate(solid)
        if places and seed > 0.0:
            where, index = zip(*places, strict=True)
            pools = _pools(model, solid, solids, locate)
            out.append(SolidEntries(solid, seed, model.units_of(solid), index, where, pools))
    return out


def _pools(model: CompiledModel, solid: str, solids, locate: Locate):
    """What ``solid`` can be made of: for each species its precipitation
    consumes, that species and the other seeded solids it can come from, each as
    ``(positions, amount of solid per unit)``.

    A solid's metal is mostly held in the other minerals it competes with, so
    the dissolved metal alone would understate it.
    """
    uses = {s: precipitation_use(model, s) for s in solids}
    pools = []
    for reactant, used in uses[solid].items():
        sources = [(reactant, 1.0)]
        sources += [(s, u[reactant]) for s, u in uses.items() if s != solid and reactant in u]
        pools.append(
            tuple((tuple(i for _, i in locate(s)), amount / used) for s, amount in sources)
        )
    return tuple(pools)


def contiguous(model: CompiledModel, places: Sequence[str]) -> Locate:
    """The ``locate`` of a state of one whole concentration vector per place."""
    n = model.n_species
    return lambda species: [
        (name, k * n + model.species_index[species]) for k, name in enumerate(places)
    ]


def growth_probe(rhs: Callable, entries: Sequence[SolidEntries]) -> Callable:
    """Compile the supply and growth of a trace of each solid.

    Parameters
    ----------
    rhs : callable
        ``rhs(t, state, args) -> dstate/dt`` over flat states.
    entries : sequence of SolidEntries

    Returns
    -------
    callable
        ``probe(t, states, args)`` over ``n`` states, returning for each solid
        ``(supply, G)``: its rates at none of it, shape ``(n, places)``, and
        the matrix ``G`` of the module docstring, shape ``(n, places, places)``.
    """

    def one(t, state, args):
        # Every perturbed state goes through one batched evaluation, so the
        # right-hand side is traced and compiled once however many solids.
        trials = []
        for e in entries:
            idx = jnp.asarray(e.index)
            bare = state.at[idx].set(0.0)
            trials += [bare[None], jax.vmap(lambda i, b=bare, s=e.seed: b.at[i].set(s))(idx)]
        rates = jax.vmap(lambda y: rhs(t, y, args))(jnp.concatenate(trials))
        out, row = [], 0
        for e in entries:
            idx = jnp.asarray(e.index)
            supply = rates[row, idx]
            traced = rates[row + 1 : row + 1 + len(e.index)][:, idx]
            out.append((supply, (traced - supply).T / e.seed))
            row += 1 + len(e.index)
        return out

    return jax.jit(jax.vmap(one, in_axes=(0, 0, None)))


def _could_form(e: SolidEntries, states: np.ndarray) -> np.ndarray:
    """The most of a solid each state's reactants could make, shape ``(n,)``:
    the scarcest reactant's pool, each source read where it is highest."""
    made = [
        sum(
            np.maximum(states[:, list(positions)], 0.0).max(axis=1, initial=0.0) * per
            for positions, per in pool
        )
        for pool in e.pools
    ]
    return np.min(made, axis=0)


def _growing(e: SolidEntries, t, supply, G) -> AbsentMineral | None:
    """The mineral, when a trace grows in one state, else ``None``."""
    if not np.isfinite(G).all() or np.max(supply) > ABSENT_FRACTION * e.seed:
        return None
    values, vectors = np.linalg.eig(G)
    k = int(np.argmax(np.real(values)))
    rate = float(np.real(values[k]))
    if not rate > GROWTH_RTOL * np.max(np.abs(G)):
        return None
    return AbsentMineral(e, float(t), rate, e.where[int(np.argmax(np.abs(vectors[:, k])))])


def absent_minerals(
    entries: Sequence[SolidEntries], t, states, args: Any, probe: Callable[[], Callable]
) -> list[AbsentMineral]:
    """The solids absent from a returned solution that a trace would grow into.

    Parameters
    ----------
    entries : sequence of SolidEntries
    t : array-like
        Where each state was saved, shape ``(n,)``.
    states : array-like
        The flat states, shape ``(n, size)``.
    args : pytree
        What ``probe`` passes the right-hand side.
    probe : callable
        Returns the compiled :func:`growth_probe`. Called only when a solid
        that could form is absent from some state, so other solves compile
        nothing.

    Returns
    -------
    list of AbsentMineral
        At most one per solid: the state where a trace grows fastest. Empty
        when a value is traced (a solve inside ``jit`` or ``grad``), which has
        no value to read.
    """
    if not entries or is_traced(*jax.tree_util.tree_leaves((t, states, args))):
        return []
    t, states = np.asarray(t), np.asarray(states)
    # A fixed number of rows, so every solve of a system shares one program.
    rows = np.linspace(0, len(t) - 1, MAX_STATES).round().astype(int)
    t, states = t[rows], states[rows]
    distinct = np.unique(rows, return_index=True)[1]
    absent = [
        (states[:, list(e.index)].max(axis=1) <= ABSENT_FRACTION * e.seed)
        & (_could_form(e, states) > WORTHWHILE_SEEDS * e.seed)
        for e in entries
    ]
    if not np.any(absent):
        return []
    results = probe()(jnp.asarray(t), jnp.asarray(states), args)
    found = []
    for e, missing, (supply, G) in zip(entries, absent, results, strict=True):
        supply, G = np.asarray(supply), np.asarray(G)
        growing = [
            g
            for i in distinct
            if missing[i] and (g := _growing(e, t[i], supply[i], G[i])) is not None
        ]
        if growing:
            found.append(max(growing, key=lambda g: g.rate))
    return found


def warn_absent_minerals(
    what: str, found: Sequence[AbsentMineral], unit: str | None, axis: str = "t"
) -> None:
    """Warn with :class:`AbsentMineralWarning` of what :func:`absent_minerals`
    found; nothing when it found none.

    Parameters
    ----------
    what : str
        The result, as the message names it (``"plant solve"``).
    found : sequence of AbsentMineral
    unit : str or None
        The time unit of the rates.
    axis : str
        The name of the coordinate the states were saved along.
    """
    if not found:
        return
    per = f"per {unit}" if unit else "per time unit"
    parts = [
        f"{m.entries.solid} is absent"
        + (f" at {axis} = {m.t:g}" if np.isfinite(m.t) else "")
        + f", where a trace of it would grow at {m.rate:.3g} {per}"
        + (f" (most in {m.where})" if m.where else "")
        for m in found
    ]
    seeds = ", ".join(f"{m.entries.solid} {m.entries.seed:g} {m.entries.units}" for m in found)
    warnings.warn(
        f"The {what} has none of a mineral that would precipitate: {'; '.join(parts)}. "
        "Such a mineral forms only onto solid already there, so with none it never starts (or "
        "only from round-off) and what it would remove stays dissolved. Start from a state that "
        f"holds a trace of it everywhere (the model's defaults: {seeds}), and if a metal is "
        "dosed later, put a trace in its reagent or feed too, since the first can dissolve.",
        AbsentMineralWarning,
        skip_file_prefixes=USER_CALL_SKIP,
    )
