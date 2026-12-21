"""What crosses a plant's boundary at one instant: the mass balance's flux terms.

The mass balance (:mod:`aquakin.plant.balance`) closes inventory against what
entered and left the plant. Everything it integrates over time is one of the
:class:`BoundaryTerms` read here at one ``(t, state)``:

- each influent's stream and each dosing unit's dose flow (what entered);
- every unit output stream (the terminal ones are what left);
- each reactive unit's reaction term and the volumes it acts on, each aerated
  unit's oxygen and co-stripped gas transfer, and what each unit vents through
  its own gas phase (the gas terms).

:func:`boundary_terms_at` reads them all from one
:func:`~aquakin.plant.unit_sweep.unit_sweep`, the evaluation the plant's
right-hand side makes, so each unit is evaluated with the inputs and signals
the solve gave it, by the unit's own methods: nothing here re-derives what a
unit does. :func:`boundary_terms` is the same over a solution's saved times,
for the trapezoid rule.

``Plant.solve(balance=True)`` integrates them in the solve instead:
:func:`flux_rates` turns the terms into one rate per species and term,
:func:`flux_integrand` is that vector as a function of the state, which the
solve carries as a :class:`~aquakin.integrate.quadrature.Quadrature` on its
own stages, and :class:`BoundaryFlux` holds the result, laid out by
:class:`FluxLayout`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.plant.dosing import dose_flow_at
from aquakin.plant.flow_setpoint import influent_stream
from aquakin.plant.unit_sweep import unit_sweep
from aquakin.plant.units import (
    GasExportUnit,
    OxygenTransferUnit,
    ReactionBalanceUnit,
    ReagentDosingUnit,
)


class BoundaryTerms(NamedTuple):
    """The balance's flux terms at one instant (or, over saved times, each with
    a leading ``n_t`` axis).

    Every term is per the plant's time unit and in each model's own units; the
    balance weighs them by their components' content.

    Attributes
    ----------
    influents : dict
        ``{influent: (Q, C)}``, each influent's flow and concentrations.
    doses : dict
        ``{dosing unit: Q}``, each :class:`~aquakin.plant.units.ReagentDosingUnit`'s
        dose flow (its reagent's composition is fixed).
    outlets : dict
        ``{(unit, port): (Q, C)}``, every unit output stream.
    reactions : dict
        ``{unit: (reaction, volumes)}`` for each
        :class:`~aquakin.plant.units.ReactionBalanceUnit`: its reaction term per
        volume and the volume each species' term acts on.
    transfers : dict
        ``{unit: (oxygen, stripped)}`` for each reactive
        :class:`~aquakin.plant.units.OxygenTransferUnit`: its aeration transfer
        per volume, on the aerated oxygen and on the co-stripped gases.
    gas_exports : dict
        ``{unit: vented}`` for each :class:`~aquakin.plant.units.GasExportUnit`:
        what it vents through its own gas phase.
    """

    influents: dict
    doses: dict
    outlets: dict
    reactions: dict
    transfers: dict
    gas_exports: dict


def reactive_units(plant) -> list[str]:
    """The units whose reaction term the balance integrates, in plant order."""
    return [n for n in plant._unit_order if isinstance(plant.units[n], ReactionBalanceUnit)]


def boundary_terms_at(plant, t, state_full, params_full, maps=(None, None)) -> BoundaryTerms:
    """The balance's flux terms at one instant, from one sweep of the plant.

    Parameters
    ----------
    plant : Plant
        The plant, with its state and parameter layouts built.
    t : jnp.ndarray
        Time (the plant's native unit).
    state_full : jnp.ndarray
        The flat plant state at ``t``.
    params_full : jnp.ndarray
        The full plant parameter vector.
    maps : tuple, optional
        The cached ``(recycle_map, flow_map)``
        (``RecycleResolver.cached_maps``), or ``(None, None)`` to probe them.

    Returns
    -------
    BoundaryTerms
    """
    states = plant._split_state(state_full)
    recycle_map, flow_map = maps
    sweep = unit_sweep(plant, t, states, params_full, None, recycle_map, flow_map)
    unit_params = {name: plant._params_for_unit(name, params_full) for name in plant.units}

    influents = {}
    for name in plant.influents:
        stream = influent_stream(plant, name, t, params_full, None)
        influents[name] = (stream.Q, stream.C)
    doses = {
        name: dose_flow_at(unit, sweep.signals.get(name), unit_params[name])
        for name, unit in plant.units.items()
        if isinstance(unit, ReagentDosingUnit)
    }
    outlets = {key: (stream.Q, stream.C) for key, stream in sweep.outputs.items()}

    reactions, transfers = {}, {}
    for name in reactive_units(plant):
        unit = plant.units[name]
        args = (states[name], sweep.inputs[name], unit_params[name], sweep.signals[name])
        reactions[name] = (
            unit.reaction_term(*args),
            unit.reaction_volumes(states[name], unit_params[name]),
        )
        if isinstance(unit, OxygenTransferUnit):
            transfers[name] = unit.oxygen_transfer(
                t, states[name], sweep.inputs[name], unit_params[name], sweep.signals[name]
            )
    gas_exports = {
        name: plant.units[name].gas_export(states[name], params=unit_params[name])
        for name in plant._state_layout
        if isinstance(plant.units[name], GasExportUnit)
    }
    return BoundaryTerms(influents, doses, outlets, reactions, transfers, gas_exports)


def boundary_terms(plant, solution, params) -> BoundaryTerms:
    """:func:`boundary_terms_at` at every saved time of ``solution``, batched by
    one :func:`jax.vmap`, each term with a leading ``n_t`` axis.

    Parameters
    ----------
    plant : Plant
        The solved plant, with its layouts built.
    solution : PlantSolution
        The saved trajectory (its native times and states are read).
    params : jnp.ndarray
        The plant parameter vector the solve used.

    Returns
    -------
    BoundaryTerms
    """
    params_full = plant._coerce_params(params)
    ts = jnp.asarray(solution.t_native)
    states_flat = jnp.asarray(solution.state)
    maps = plant._recycle.cached_maps(ts[0], plant._split_state(states_flat[0]), params_full)
    return jax.vmap(lambda t_i, row: boundary_terms_at(plant, t_i, row, params_full, maps))(
        ts, states_flat
    )


#: The kinds of flux a solve integrates, in the order their blocks are laid out
#: at each instant: what entered, what left, and the gas terms.
FLUX_KINDS = ("influent", "dose", "outlet", "reaction", "oxygen", "stripped", "gas_export")


def flux_rates(plant, terms: BoundaryTerms) -> dict:
    """Each boundary flux at one instant, per species: ``{(kind, name): rate}``.

    The rate of each species of the term's model, per the plant's time unit:
    a stream's ``Q·C``, a dose's flow times its reagent's composition, a
    reaction term or an aeration transfer times the volume it acts on, and what
    a unit vents. These are what :func:`flux_integrand` integrates; the balance
    weighs their integrals by the components' content.

    Parameters
    ----------
    plant : Plant
        The plant the terms were read from.
    terms : BoundaryTerms
        The terms at one instant (:func:`boundary_terms_at`).

    Returns
    -------
    dict
        ``{(kind, name): (n_species,) array}`` in :data:`FLUX_KINDS` order, then
        plant order; ``name`` is a unit or influent, or ``(unit, port)`` for an
        outlet.
    """
    rates = {}
    for name, (Q, C) in terms.influents.items():
        rates[("influent", name)] = Q * C
    for name, Q in terms.doses.items():
        rates[("dose", name)] = Q * jnp.asarray(plant.units[name].reagent.composition)
    for key, (Q, C) in terms.outlets.items():
        rates[("outlet", key)] = Q * C
    for name, (reaction, volumes) in terms.reactions.items():
        rates[("reaction", name)] = reaction * volumes
    for name, (oxygen, stripped) in terms.transfers.items():
        volumes = terms.reactions[name][1]
        rates[("oxygen", name)] = oxygen * volumes
        rates[("stripped", name)] = stripped * volumes
    for name, vented in terms.gas_exports.items():
        rates[("gas_export", name)] = vented
    return dict(sorted(rates.items(), key=lambda item: FLUX_KINDS.index(item[0][0])))


class FluxBlock(NamedTuple):
    """One block of the integrated fluxes: a term's species, ``[start, start + size)``."""

    kind: str
    name: str | tuple
    start: int
    size: int


@dataclass(frozen=True)
class FluxLayout:
    """Where each boundary flux sits in the vector a solve integrates.

    Attributes
    ----------
    blocks : tuple of FluxBlock
        In :func:`flux_rates` order.
    size : int
        The vector's length.
    """

    blocks: tuple[FluxBlock, ...]
    size: int

    def block(self, kind: str, name) -> FluxBlock:
        """The block of the term ``(kind, name)``.

        Raises
        ------
        KeyError
            If the plant has no such term.
        """
        for b in self.blocks:
            if b.kind == kind and b.name == name:
                return b
        raise KeyError(f"no integrated {kind} flux named {name!r}")

    def named(self, kind: str) -> list:
        """The names of the terms of one kind, in layout order."""
        return [b.name for b in self.blocks if b.kind == kind]


def flux_layout(plant, t, state_full, params_full) -> FluxLayout:
    """The layout of the plant's boundary fluxes, from their shapes at one instant.

    Only the shapes are evaluated (:func:`jax.eval_shape`), so nothing runs and
    the inputs may be traced.

    Parameters
    ----------
    plant : Plant
        The plant, with its layouts built.
    t : float or jnp.ndarray
        A time.
    state_full : jnp.ndarray
        A flat plant state.
    params_full : jnp.ndarray
        The full parameter vector.

    Returns
    -------
    FluxLayout
    """
    keys = []

    def rates(t_, y_, p_):
        by_term = flux_rates(plant, boundary_terms_at(plant, t_, y_, p_))
        keys.extend(by_term)
        # A list keeps the integrand's order; a dict's leaves come back sorted.
        return list(by_term.values())

    shapes = jax.eval_shape(rates, jnp.asarray(t, dtype=float), state_full, params_full)
    blocks, start = [], 0
    for (kind, name), shape in zip(keys, shapes, strict=True):
        size = int(np.prod(shape.shape))
        blocks.append(FluxBlock(kind, name, start, size))
        start += size
    return FluxLayout(tuple(blocks), start)


def flux_integrand(plant, maps):
    """The vector of boundary fluxes a solve integrates, as a function of
    ``(t, state, params)``, in :func:`flux_layout` order.

    It reads the plant through :func:`boundary_terms_at` with the solve's own
    cached recycle and flow maps, so each stage sees the streams the right-hand
    side saw there.

    Parameters
    ----------
    plant : Plant
        The plant being solved.
    maps : tuple
        The solve's cached ``(recycle_map, flow_map)``.

    Returns
    -------
    callable
        ``integrand(t, state_full, params_full) -> (layout.size,)``.
    """

    def integrand(t, state_full, params_full):
        rates = flux_rates(plant, boundary_terms_at(plant, t, state_full, params_full, maps))
        return jnp.concatenate([jnp.ravel(r) for r in rates.values()])

    return integrand


@dataclass(frozen=True)
class BoundaryFlux:
    """The boundary fluxes a solve integrated (``Plant.solve(balance=True)``).

    Each is the running integral, from the solve's start, of a term of
    :func:`flux_rates`, at every saved time: what entered through each influent
    and dosing unit, what left through each unit output, each reactive unit's
    reaction, each aerated unit's transfer and what each unit vented. They are
    integrated on the solver's own steps and stages, so a balance read from them
    does not depend on the saved times.

    Attributes
    ----------
    values : jnp.ndarray
        Shape ``(n_t, layout.size)``, per species of each term's model.
    layout : FluxLayout
        Where each term sits.
    """

    values: jnp.ndarray
    layout: FluxLayout

    def rows(self, keep) -> BoundaryFlux:
        """The fluxes at the saved times ``keep`` selects (a mask or indices), as
        a solution cut to them keeps its states; each still runs from the
        solve's start.

        Parameters
        ----------
        keep : array-like
            A boolean mask over the saved times, or their indices.

        Returns
        -------
        BoundaryFlux
        """
        return BoundaryFlux(self.values[keep], self.layout)

    def over_window(self, kind: str, name) -> np.ndarray:
        """What the term ``(kind, name)`` integrated between the first and the
        last saved time, per species.

        Parameters
        ----------
        kind : str
            One of :data:`FLUX_KINDS`.
        name : str or tuple
            The influent or unit, or ``(unit, port)`` for an outlet.

        Returns
        -------
        numpy.ndarray
            Shape ``(n_species,)``.

        Raises
        ------
        KeyError
            If the solve integrated no such term.
        """
        b = self.layout.block(kind, name)
        values = np.asarray(self.values)
        return values[-1, b.start : b.start + b.size] - values[0, b.start : b.start + b.size]
