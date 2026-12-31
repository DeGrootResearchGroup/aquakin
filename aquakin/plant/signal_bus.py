"""The control-signal bus: checks of who publishes and who reads each signal.

Controllers publish named scalar signals and actuated units read them (see
:mod:`aquakin.plant.control`). The checks here run when a plant's state layout
is built, before the right-hand side is traced, so a wiring mistake is a clear
error naming the unit rather than a ``KeyError`` from inside a jitted solve.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import jax.numpy as jnp

from aquakin.plant.errors import WiringError
from aquakin.plant.streams import Stream
from aquakin.plant.translators import (
    IdentityTranslator,
    UnitScalingTranslator,
    end_models,
    passes_on_as_is,
)
from aquakin.plant.units import (
    SensedModelReader,
    SensedUnit,
    SignalCheckedUnit,
    SignalProducer,
    SpeciesReader,
    StateSensor,
    sensed_concentration,
    stream_model,
)

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.plant.plant import Plant


def signals_published(unit) -> tuple[str, ...]:
    """The signal names ``unit`` publishes (its ``signal_names``; none if it
    declares none)."""
    return tuple(getattr(unit, "signal_names", ()) or ())


def signals_required(unit) -> tuple[str, ...]:
    """The signal names ``unit`` reads in its ``rhs`` and outputs (its
    ``required_signals``; none if it declares none)."""
    return tuple(getattr(unit, "required_signals", ()) or ())


def validate_control_signals(units: Mapping) -> None:
    """Cross-check the control-signal bus: every published signal name is
    unique, and every signal a unit *consumes* is *published* by some unit.

    A unit under closed-loop control (a ``CSTRUnit`` whose ``aeration`` has a
    DO setpoint) reads ``signals[name]`` in its ``rhs``; if no controller publishes
    ``name`` -- a forgotten or mistyped wiring -- that read is a bare
    ``KeyError`` from deep inside the first jitted solve. This runs at
    topology setup (before the RHS is traced) and raises a clear error
    naming the unit, the missing signal, and the available signals instead.

    Two controllers publishing the *same* signal name are also rejected here:
    the bus is gathered with ``dict.update`` (see :meth:`Plant._compute_signals`),
    so a duplicate would silently overwrite -- whichever unit runs later wins
    and the other's output is discarded while its integral state keeps
    winding. That is caught up front as a clear error rather than a silent
    wrong closed loop.

    Conservative by design: a unit that publishes signals declares their
    names via ``signal_names``; if any signal *producer* (one exposing
    ``signal_outputs``) does not declare ``signal_names``, the published set
    is unknown, so validation is skipped rather than risk rejecting a valid
    plant.

    A :class:`~aquakin.plant.units.SignalCheckedUnit` checks its own reads
    against the published signals first, so its message can be specific.

    Parameters
    ----------
    units : mapping of str to Unit
        The plant's units, by name.

    Raises
    ------
    ValueError
        If two units publish one signal, or a unit reads a signal none publishes.
    """
    unknown_publisher = any(
        isinstance(u, SignalProducer) and not hasattr(u, "signal_names") for u in units.values()
    )
    if unknown_publisher:
        return
    published: set[str] = set()
    publisher_of: dict[str, str] = {}
    for name, unit in units.items():
        for sig in signals_published(unit):
            if sig in publisher_of:
                raise ValueError(
                    f"Control signal '{sig}' is published by both "
                    f"'{publisher_of[sig]}' and '{name}'. Signal names must be "
                    f"unique -- the bus gathers them by name, so a duplicate "
                    f"would silently overwrite. Give the controllers distinct "
                    f"signal names."
                )
            publisher_of[sig] = name
            published.add(sig)
    for unit in units.values():
        if isinstance(unit, SignalCheckedUnit):
            unit.check_signals(dict(publisher_of))
    for name, unit in units.items():
        for sig in signals_required(unit):
            if sig not in published:
                raise ValueError(
                    f"Unit '{name}' consumes control signal '{sig}', which "
                    f"no unit in this plant publishes. Published signals: "
                    f"{sorted(published) or '(none)'}. Add a controller "
                    f"(e.g. a PIController) that publishes '{sig}', or fix "
                    f"the signal name."
                )


def check_sensed_inputs(units: Mapping, inputs_by_unit: Mapping[str, Sequence]) -> None:
    """Check that every signal producer reads only what its sensor can supply.

    The bus is computed before the plant's stream sweep, so a producer's sensed
    stream is the source unit's outlet evaluated from its state
    (:func:`~aquakin.plant.units.sensed_concentration`). That is the outlet the
    sweep gives only for the species the source declares
    (:meth:`~aquakin.plant.units.SensedUnit.sensed_species`): any other read
    would be a number that is not the concentration it names. Each producer's
    reads (:class:`~aquakin.plant.units.SpeciesReader`, or every species when it
    does not declare them) are checked against that declaration. Through a
    translator that mixes species, every species of the source is read.

    Parameters
    ----------
    units : mapping of str to Unit
        The plant's units, by name.
    inputs_by_unit : mapping of str to sequence of Connection
        The connections into each unit.

    Raises
    ------
    WiringError
        If a producer reads a species its source unit cannot supply from its
        state on the connected outlet, or senses an influent directly.
    """
    for name, unit in units.items():
        if not isinstance(unit, SignalProducer) or isinstance(unit, StateSensor):
            continue  # a StateSensor reads the swept stream, in its rhs
        for conn in inputs_by_unit.get(name, ()):
            if conn.from_unit is None:
                raise WiringError(
                    f"Unit '{name}' senses influent '{conn.from_port}' directly, which is "
                    f"not supported: controllers are evaluated from the units' states, "
                    f"before the plant's streams. Sense the reactor it feeds instead."
                )
            source = units[conn.from_unit]
            read = _species_read(unit, source, conn)
            offered = (
                source.sensed_species(conn.from_port)
                if isinstance(source, SensedUnit)
                else frozenset()
            )
            missing = read - offered
            if missing:
                raise WiringError(_unsensed_message(name, conn, source, missing, offered))


def _species_read(unit, source, conn) -> frozenset[str]:
    """The source species ``unit`` reads through connection ``conn``."""
    every = frozenset(source.model.species)
    if not isinstance(unit, SpeciesReader):
        return every
    read = unit.species_read(conn.to_port)
    if read and not isinstance(conn.translator, (IdentityTranslator, UnitScalingTranslator)):
        return every  # a translator that mixes species reads all of the source's
    return read


def _unsensed_message(name: str, conn, source, missing, offered) -> str:
    """Why ``name`` cannot read ``missing`` from ``conn``'s source, and the fix."""
    where = f"'{conn.from_unit}.{conn.from_port}'"
    if not offered:
        why = (
            f"'{conn.from_unit}' ({type(source).__name__}) does not set that outlet's "
            f"concentrations from its own state: they follow its feed"
        )
    else:
        why = (
            f"from its own state '{conn.from_unit}' sets only {sorted(offered)} there; "
            f"the rest follow its feed"
        )
    return (
        f"Unit '{name}' reads {sorted(missing)} from {where}, but {why}. Controllers are evaluated before the plant's streams, "
        f"so they can only sense what a unit's state determines. Sense a reactor "
        f"instead (e.g. a CSTRUnit): set sensor= on the loop (a unit, or an outlet "
        f"as 'unit.port'), or connect the reactor's outlet to '{name}.{conn.to_port}'. "
        f"Or measure {where} with a Sensor, which can sense any stream, and read its signal."
    )


def producer_inputs(
    plant: Plant, name: str, t, states: Mapping, params_full, signals: dict
) -> dict:
    """The streams signal producer ``name`` reads, before the plant's stream sweep.

    Each sensed source's outlet is evaluated from the source's state alone
    (:func:`~aquakin.plant.units.sensed_concentration`), so no swept stream is
    needed; :func:`check_sensed_inputs` has checked that it supplies what the
    producer reads. A :class:`~aquakin.plant.units.StateSensor` publishes from
    its own state and reads no stream here.

    Parameters
    ----------
    plant : Plant
        The plant, its layouts built.
    name : str
        The producer.
    t : scalar
        The plant clock.
    states : mapping of str to jnp.ndarray
        Every unit's state.
    params_full : jnp.ndarray
        The plant's parameter vector.
    signals : mapping
        The bus built so far, which a sensed source may read.

    Returns
    -------
    dict of str to Stream
        The producer's inputs by port.
    """
    if isinstance(plant.units[name], StateSensor):
        return {}
    sensed_outputs: dict[tuple[str, str], Stream] = {}
    # check_sensed_inputs has refused a producer sensing an influent directly.
    for conn in plant._inputs_by_unit.get(name, ()):
        assert conn.from_unit is not None, "a producer senses no influent directly"
        src = plant.units[conn.from_unit]
        C = sensed_concentration(
            src,
            conn.from_port,
            t,
            states[conn.from_unit],
            plant._params_for_unit(conn.from_unit, params_full),
            signals,
        )
        sensed_outputs[(conn.from_unit, conn.from_port)] = Stream(
            Q=jnp.zeros(()), C=C, model=stream_model(src, conn.from_unit, "be sensed")
        )
    return plant._collect_inputs(name, sensed_outputs, {}, params_full=params_full)


def followed_model(plant: Plant, conn):
    """The model the instrument at the end of ``conn`` reads in, when that is no
    longer its own.

    A sensor or a controller connected to a unit of its own model measures by the
    model that unit runs now. One that was given another model, when it was
    connected or since, or that senses through a translator, keeps its own.

    Parameters
    ----------
    plant : Plant
    conn : Connection

    Returns
    -------
    CompiledModel or None
        The sensed unit's model; ``None`` when the target is no such instrument
        or reads in its own model.
    """
    unit = plant.units[conn.to_unit]
    if not isinstance(unit, SensedModelReader) or unit.model is None or conn.from_unit is None:
        return None
    if not passes_on_as_is(conn.translator) or conn.shared_model is not unit.model:
        return None
    sensed, _ = end_models(plant, conn)
    if sensed is None or sensed is unit.model or sensed.species != unit.model.species:
        return None
    return sensed


def unit_as_run(plant: Plant, name: str, params_full) -> tuple:
    """Unit ``name`` and its parameter vector, as its ``rhs`` and signals are
    evaluated.

    An instrument reads in the model of the unit it senses where it follows it
    (:func:`followed_model`), at the run's values of that model's parameters.

    Parameters
    ----------
    plant : Plant
        The plant, its layouts built.
    name : str
        The unit.
    params_full : jnp.ndarray
        The plant's parameter vector.

    Returns
    -------
    tuple of (Unit, jnp.ndarray)
        The plant's own unit and its slice of ``params_full``, or the unit
        reading in the sensed model with that model's parameters in front of its
        settings.
    """
    unit = plant.units[name]
    params = plant._params_for_unit(name, params_full)
    if not isinstance(unit, SensedModelReader) or unit.model is None:
        return unit, params
    for conn in plant._inputs_by_unit.get(name, ()):
        sensed = followed_model(plant, conn)
        if sensed is not None and conn.from_unit is not None:
            run = plant._params_for_unit(conn.from_unit, params_full)[: sensed.n_params]
            settings = params[unit.model.n_params :]
            return unit.in_sensed_model(sensed), jnp.concatenate([run, settings])
    return unit, params


def order_signal_producers(units: Mapping, unit_order: Sequence[str]) -> tuple[str, ...]:
    """The signal producers, each after the producers whose signals it reads.

    A producer reads the bus built before it (the cascade of one law reading
    another's output), so the plant gathers the bus in this order. It is the
    plant's unit order wherever the reads allow, so a plant without cascades
    computes its signals exactly as before. A producer that declares no
    ``signal_names`` publishes nothing known and is placed by its reads alone.

    Parameters
    ----------
    units : mapping of str to Unit
        The plant's units, by name.
    unit_order : sequence of str
        The plant's unit order, which breaks ties.

    Returns
    -------
    tuple of str
        The names of the :class:`~aquakin.plant.units.SignalProducer` units.

    Raises
    ------
    ValueError
        If producers read each other's signals in a cycle; the message names it.
    """
    producers = [n for n in unit_order if isinstance(units[n], SignalProducer)]
    publisher = {sig: n for n in producers for sig in signals_published(units[n])}
    reads = {
        n: {publisher[sig]: sig for sig in signals_required(units[n]) if sig in publisher}
        for n in producers
    }
    order: list[str] = []
    pending = list(producers)
    while pending:
        ready = next((n for n in pending if all(d in order for d in reads[n])), None)
        if ready is None:
            raise ValueError(_cycle_message(pending, reads))
        order.append(ready)
        pending.remove(ready)
    return tuple(order)


def _cycle_message(pending: list[str], reads: dict[str, dict[str, str]]) -> str:
    """Name one cycle among the producers left unordered.

    Every one of them reads another of them, so following reads from the first
    must come back to a producer already seen.
    """
    path = [pending[0]]
    while True:
        dep = next(d for d in reads[path[-1]] if d in pending)
        if dep in path:
            cycle = path[path.index(dep) :] + [dep]
            break
        path.append(dep)
    steps = ", ".join(
        f"'{a}' reads '{reads[a][b]}' from '{b}'" for a, b in itertools.pairwise(cycle)
    )
    return (
        f"Signal producers read each other in a cycle: {' -> '.join(cycle)} ({steps}). "
        f"Each producer is computed from the signals published before it, so a cycle "
        f"has no order; break it, for example by reading a measured stream instead."
    )
