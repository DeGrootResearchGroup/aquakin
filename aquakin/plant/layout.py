"""How a plant's flowsheet is laid out, as values derived from its structure.

A :class:`~aquakin.plant.plant.Plant` is edited; what a solve needs to know of
its shape is derived from it here, by functions of the units and connections
alone, as values that are replaced whole and never changed:

- :class:`Topology` (:func:`build_topology`): the order the right-hand side
  evaluates the units in, and the recycle edges it cuts;
- :class:`StateMap` (:func:`build_state_map`): each unit's slice of the flat
  state vector, and the temperature block after them;
- :class:`ParameterLayout` (:func:`build_parameter_layout`): each model's and
  each unit's block of the flat parameter vector;
- :func:`connections_by_unit`: the connections grouped by destination.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TypeVar

import jax
import jax.numpy as jnp

from aquakin.plant.streams import Stream
from aquakin.plant.translators import StateTranslator
from aquakin.plant.units import Unit, stream_model

if TYPE_CHECKING:
    from aquakin.core.model import CompiledModel


class ReadOnlyMapping(Mapping):
    """A dict that takes no assignment.

    Unlike ``types.MappingProxyType`` it can be copied, so ``copy.deepcopy`` of a
    plant or a solution works.

    Parameters
    ----------
    items : Mapping
        What it holds; not copied, so keep no other reference to it.
    """

    __slots__ = ("_items",)

    def __init__(self, items: Mapping) -> None:
        self._items = items

    def __getitem__(self, key):
        return self._items[key]

    def __iter__(self):
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return f"ReadOnlyMapping({self._items!r})"


@dataclass(frozen=True)
class Connection:
    """A directed stream connection between two units (or from an influent
    source). ``from_unit=None`` indicates the source is an external
    influent named by ``from_port``; otherwise ``from_port`` is one of
    ``from_unit.output_ports``."""

    from_unit: str | None
    from_port: str
    to_unit: str
    to_port: str
    translator: StateTranslator
    initial_value: Stream | None = None  # used to seed recycle edges on the first pass


@dataclass(frozen=True)
class ParameterLayout:
    """Maps named slices of the flat plant parameter vector to model /
    plant-level concerns.

    For BSM1 every CSTR uses the same ASM1 model so we have *one*
    kinetic-parameter block.

    :func:`build_parameter_layout` makes it from the plant's models and
    settings; users typically don't construct it directly.
    """

    model_param_blocks: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    # (start_index, length) per kinetic model, keyed by model.name.
    # All units sharing a model see the same block.
    # (start_index, length) per unit that carries differentiable flow setpoints
    # (RAS / recycle / wastage pumps, clarifier underflow, ...), keyed by unit
    # name. Appended after the kinetic blocks, so kinetic indices are unchanged.
    unit_flow_blocks: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    total_size: int = 0

    @property
    def kinetic_size(self) -> int:
        """Total length of the kinetic (model) parameter blocks."""
        return sum(size for _, size in self.model_param_blocks.values())


@dataclass(frozen=True)
class Topology:
    """The order a plant's units are evaluated in and the edges that close a loop.

    Attributes
    ----------
    unit_order : tuple of str
        The unit names, each after the units that feed it forward.
    recycle_conns : tuple of Connection
        The recycle (back-edge) connections: those given an ``initial_value``,
        then those cut to break a cycle, each in connection order.
    recycle_keys : tuple of (str, str)
        ``(unit, port)`` of each recycle connection's source, edge for edge.
    recycle_seeds : Mapping
        A zero-flow stream, by key, for each recycle connection that was cut
        (one given an ``initial_value`` is seeded by it).
    """

    unit_order: tuple[str, ...] = ()
    recycle_conns: tuple[Connection, ...] = ()
    recycle_keys: tuple[tuple[str, str], ...] = ()
    recycle_seeds: Mapping[tuple[str, str], Stream] = field(default_factory=dict)


@dataclass(frozen=True)
class StateMap:
    """Where each part of a plant's state sits in the flat state vector.

    Attributes
    ----------
    slices : Mapping
        ``(start, size)`` of each unit's state, in evaluation order.
    temperature_units : tuple of str
        The units whose temperature is a state, in the order of the block.
    temperature_block : (int, int)
        ``(start, size)`` of the temperature states, after every unit's slice.
    total_size : int
        The length of the flat state vector.
    """

    slices: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    temperature_units: tuple[str, ...] = ()
    temperature_block: tuple[int, int] = (0, 0)
    total_size: int = 0


def build_topology(
    units: Mapping[str, Unit], added: Sequence[str], connections: Sequence[Connection]
) -> Topology:
    """The evaluation order of a plant's units and its recycle edges.

    Topologically sorts the feed-forward connection graph, so units can be
    added in any order. A connection carrying an explicit ``initial_value`` is
    treated as a declared recycle and cut first (so its seed sits on the cut
    edge); any cycle remaining in the rest is broken deterministically: Kahn's
    algorithm with an insertion-order tie-break, and when it stalls the
    earliest-added remaining unit has its still-active incoming edges cut
    (those become auto-detected recycles, zero-flow seeded). Deterministic, so
    the state and parameter layouts are stable, and for a plant whose units
    were already added in a valid evaluation order it reproduces that order and
    recycle set exactly.

    Parameters
    ----------
    units : Mapping
        The plant's units by name.
    added : sequence of str
        Their names in the order they were added.
    connections : sequence of Connection
        The plant's connections.

    Returns
    -------
    Topology
    """
    pos = {u: i for i, u in enumerate(added)}
    # Each edge between units, with its source unit's name.
    unit_conns = [(c.from_unit, c) for c in connections if c.from_unit is not None]
    forced_ids = {id(c) for _src, c in unit_conns if c.initial_value is not None}

    incoming: dict[str, list[Connection]] = {u: [] for u in added}
    succ: dict[str, list[Connection]] = {u: [] for u in added}
    for src, c in unit_conns:
        if id(c) not in forced_ids:
            incoming[c.to_unit].append(c)
            succ[src].append(c)
    indeg = {u: len(incoming[u]) for u in added}

    remaining = set(added)
    cut_ids: set[int] = set()
    order: list[str] = []
    while remaining:
        ready = sorted((u for u in remaining if indeg[u] == 0), key=pos.__getitem__)
        if not ready:
            # Cycle: break it at the earliest-added remaining unit by cutting
            # its still-active incoming edges (sources not yet emitted).
            node = min(remaining, key=pos.__getitem__)
            for c in incoming[node]:
                if c.from_unit in remaining and id(c) not in cut_ids:
                    cut_ids.add(id(c))
                    indeg[node] -= 1
            ready = [node]
        node = ready[0]
        order.append(node)
        remaining.discard(node)
        for c in succ[node]:
            if id(c) not in cut_ids and c.to_unit in remaining:
                indeg[c.to_unit] -= 1

    forced = [(src, c) for src, c in unit_conns if id(c) in forced_ids]
    auto_cut = [(src, c) for src, c in unit_conns if id(c) in cut_ids]
    seeds = {}
    # Kept by the plant, whose first use may be inside a caller's ``jax.jit``.
    with jax.ensure_compile_time_eval():
        for src, c in auto_cut:
            net = stream_model(units[src], src, "seed its recycle stream")
            seeds[(src, c.from_port)] = Stream(
                Q=jnp.asarray(0.0), C=net.default_concentrations(), model=net
            )
    return Topology(
        unit_order=tuple(order),
        recycle_conns=tuple(c for _src, c in forced + auto_cut),
        recycle_keys=tuple((src, c.from_port) for src, c in forced + auto_cut),
        recycle_seeds=ReadOnlyMapping(seeds),
    )


def build_state_map(
    state_sizes: Mapping[str, int], temperature_units: Sequence[str], temperature_size: int
) -> StateMap:
    """Lay out the flat state vector: each unit's state, then the temperatures.

    Parameters
    ----------
    state_sizes : Mapping
        Each unit's state size, in evaluation order.
    temperature_units : sequence of str
        The units whose temperature is a state.
    temperature_size : int
        The length of the temperature block.

    Returns
    -------
    StateMap
    """
    slices: dict[str, tuple[int, int]] = {}
    cursor = 0
    for name, size in state_sizes.items():
        slices[name] = (cursor, size)
        cursor += size
    return StateMap(
        slices=ReadOnlyMapping(slices),
        temperature_units=tuple(temperature_units),
        temperature_block=(cursor, temperature_size),
        total_size=cursor + temperature_size,
    )


def connections_by_unit(
    unit_order: Sequence[str], connections: Sequence[Connection]
) -> Mapping[str, tuple[Connection, ...]]:
    """Group a plant's connections by destination unit.

    It lets the stream sweep look up a unit's incoming edges in O(in-degree)
    instead of scanning every connection for each unit of each pass.

    Parameters
    ----------
    unit_order : sequence of str
        The unit names; each has an entry, empty when nothing feeds it.
    connections : sequence of Connection
        The plant's connections.

    Returns
    -------
    Mapping
        ``{unit: (Connection, ...)}``, each in connection order.
    """
    inputs_by_unit: dict[str, list[Connection]] = {name: [] for name in unit_order}
    for conn in connections:
        inputs_by_unit.setdefault(conn.to_unit, []).append(conn)
    return ReadOnlyMapping({name: tuple(conns) for name, conns in inputs_by_unit.items()})


def build_parameter_layout(
    models: Sequence[CompiledModel], flow_sizes: Mapping[str, int]
) -> ParameterLayout:
    """Lay out the flat parameter vector: the kinetic models, then the settings.

    Parameters
    ----------
    models : sequence of CompiledModel
        The plant's distinct models, in block order.
    flow_sizes : Mapping
        The number of operating parameters of each unit, then each influent.
        An owner with none gets no block.

    Returns
    -------
    ParameterLayout
        The operating blocks follow the kinetic ones, so a kinetic parameter's
        index does not depend on the units' settings.
    """
    blocks: dict[str, tuple[int, int]] = {}
    cursor = 0
    for net in models:
        blocks[net.name] = (cursor, net.n_params)
        cursor += net.n_params
    flow_blocks: dict[str, tuple[int, int]] = {}
    for name, size in flow_sizes.items():
        if size:
            flow_blocks[name] = (cursor, size)
            cursor += size
    return ParameterLayout(
        model_param_blocks=ReadOnlyMapping(blocks),
        unit_flow_blocks=ReadOnlyMapping(flow_blocks),
        total_size=cursor,
    )


# ----- A plant's layouts, read by the names its modules use (bound as properties).


class Layouts:
    """What is worked out from a plant's structure, held by its working copy and read
    on the plant too.

    Attributes
    ----------
    topology : Topology
    state_map : StateMap
    parameter_layout : ParameterLayout
    inputs_by_unit : Mapping of str to tuple of Connection
    signal_order : sequence of str
    unit_order : sequence of str
        The units in the order the right-hand side evaluates them.
    derived_units : set of str
        The PI controllers added for the units' loops.
    params_unit_cache : tuple or None
        The last parameter vector split by unit (``engine._params_for_unit``).
    """

    def __init__(self, unit_order=()) -> None:
        self.topology = Topology()
        self.state_map = StateMap()
        self.parameter_layout = ParameterLayout()
        self.inputs_by_unit: Mapping[str, tuple[Connection, ...]] = {}
        self.signal_order: Sequence[str] = ()
        self.unit_order: list[str] = list(unit_order)
        self.derived_units: set[str] = set()
        self.params_unit_cache: tuple | None = None


def held_layout(name: str) -> property:
    """A plant's attribute for the entry ``name`` of its :class:`Layouts`."""
    return property(
        lambda plant: getattr(plant._layouts, name),
        lambda plant, value: setattr(plant._layouts, name, value),
    )


def _recycle_conns(self) -> tuple[Connection, ...]:
    """The recycle (back-edge) connections (:attr:`Topology.recycle_conns`)."""
    return self._topology.recycle_conns


def _recycle_keys(self) -> list[tuple[str, str]]:
    """``(unit, port)`` of each recycle connection's source, in their order."""
    return list(self._topology.recycle_keys)


def _recycle_seeds(self) -> Mapping[tuple[str, str], Stream]:
    """The zero-flow seed of each recycle connection given no ``initial_value``."""
    return self._topology.recycle_seeds


def _state_layout(self) -> Mapping[str, tuple[int, int]]:
    """``(start, size)`` of each unit's slice of the flat state vector."""
    return self._state_map.slices


def _temperature_units(self) -> list[str]:
    """The units with a temperature state, in state order."""
    return list(self._state_map.temperature_units)


def _temperature_block(self) -> tuple[int, int]:
    """``(start, size)`` of the appended temperature-state block."""
    return self._state_map.temperature_block


def _total_state_size(self) -> int:
    """The length of the flat state vector."""
    return self._state_map.total_size


F = TypeVar("F", bound=Callable)


def on_structure(method: F) -> F:
    """Run a method shared by ``Plant`` and ``CompiledPlant`` on the plant's structure:
    a plant's working copy, or a compiled plant itself."""

    @functools.wraps(method)
    def on(self, *args, **kwargs):
        return method(self._structure(), *args, **kwargs)

    return on  # type: ignore[return-value]  # the same signature
