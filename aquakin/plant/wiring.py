"""Wiring rules: each input port fed once, each material outlet consumed once.

The plant resolves a unit's inputs as ``{port: stream}``, so a second stream
wired into one input port would replace the first (its whole flow and load
lost), and an outlet wired to two material inlets would hand each of them the
outlet's full flow (mass made from nothing). :meth:`Plant.connect
<aquakin.plant.plant.Plant.connect>` and :meth:`~aquakin.plant.plant.Plant.add_influent`
refuse both (owner's decision on #1317), :meth:`~aquakin.plant.plant.Plant.add_unit`
refuses a unit that names one port twice, and :meth:`~aquakin.plant.plant.Plant.check`
reports any that reached the plant's connections another way.

A **tap** is exempt: a connection into a unit with no material outlet (a
:class:`~aquakin.plant.sensor.Sensor`, a controller) reads the stream and
carries none of it on, so an outlet may feed one material inlet and any
number of taps.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import TYPE_CHECKING

from aquakin.core.hints import did_you_mean
from aquakin.plant.edited_models import unreadable_channels
from aquakin.plant.errors import UnknownUnitError, WiringError, check_name
from aquakin.plant.translators import (
    ModelCheckedTranslator,
    SourceModelTranslator,
    TargetModelTranslator,
    UnitScalingTranslator,
    end_models,
    passes_on_as_is,
)
from aquakin.utils.units import units_match

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.plant.plant import Plant

__all__ = [
    "check_port_names",
    "connection_model_errors",
    "feed_endpoint",
    "refuse_doubled",
    "refuse_miswired",
    "remove_influent",
    "translator_mismatch",
    "wiring_errors",
]


def check_port_names(unit) -> None:
    """Refuse a unit port name the plant's addressing cannot read
    (:func:`~aquakin.plant.errors.check_name`), or one named twice.

    Raises
    ------
    WiringError
        If a port name repeats among the unit's inputs or among its outputs.
    """
    for port in [*unit.input_ports, *unit.output_ports]:
        check_name(f"port of unit '{unit.name}': port", port)
    for side, ports in (("input", unit.input_ports), ("output", unit.output_ports)):
        repeated = sorted(p for p, n in Counter(ports).items() if n > 1)
        if repeated:
            raise WiringError(
                f"unit '{unit.name}' names its {side} port {', '.join(map(repr, repeated))} "
                f"more than once; give each port a name of its own"
            )


def is_tap(plant: Plant, unit: str) -> bool:
    """Whether a connection into ``unit`` only reads the stream (no material outlet)."""
    return not plant.units[unit].output_ports


def _feeder(connection) -> str:
    if connection.from_unit is None:
        return f"influent '{connection.from_port}'"
    return f"{connection.from_unit}.{connection.from_port}"


def feed_endpoint(plant: Plant, endpoint: str) -> tuple[str, str]:
    """The ``(unit, port)`` an influent's ``to=`` names, refused when fed already
    (before the influent is registered, so a refusal leaves the plant as it was).

    Raises
    ------
    WiringError
        If another stream already feeds that port.
    """
    unit, port = plant._parse_endpoint(endpoint, role="destination")
    _refuse_second_feed(plant, unit, port)
    return unit, port


def refuse_doubled(
    plant: Plant, src_unit: str, src_port: str, dst_unit: str, dst_port: str
) -> None:
    """Refuse a connection into a fed port or out of an outlet a material inlet
    already takes (:func:`_refuse_second_feed`, :func:`_refuse_fan_out`)."""
    _refuse_second_feed(plant, dst_unit, dst_port)
    _refuse_fan_out(plant, src_unit, src_port, dst_unit)


def _refuse_second_feed(plant: Plant, unit: str, port: str) -> None:
    """Refuse a stream into an input port another stream already feeds.

    Raises
    ------
    WiringError
        Naming the stream that feeds it.
    """
    for c in plant.connections:
        if (c.to_unit, c.to_port) == (unit, port):
            raise WiringError(
                f"input port '{unit}.{port}' is already fed by {_feeder(c)}; a port takes "
                f"one stream, so join the two in a mixer first"
            )


def _refuse_fan_out(plant: Plant, unit: str, port: str, dest: str) -> None:
    """Refuse a second material consumer of an outlet (taps excepted).

    Raises
    ------
    WiringError
        Naming the unit that already takes the outlet's stream.
    """
    if is_tap(plant, dest):
        return
    for c in plant.connections:
        if (c.from_unit, c.from_port) == (unit, port) and not is_tap(plant, c.to_unit):
            raise WiringError(
                f"output port '{unit}.{port}' already feeds '{c.to_unit}.{c.to_port}'; an "
                f"outlet's stream goes to one unit, so divide it with a splitter first"
            )


def _doubled(plant: Plant) -> list[tuple[str, str]]:
    """Each input port fed more than once, then each outlet more than one
    material inlet takes: what is wrong, and which connections with what to do."""
    fed, taken = defaultdict(list), defaultdict(list)
    for c in plant.connections:
        fed[c.to_unit, c.to_port].append(_feeder(c))
        if c.from_unit is not None and not is_tap(plant, c.to_unit):
            taken[c.from_unit, c.from_port].append(f"{c.to_unit}.{c.to_port}")
    return [
        (
            f"input port '{u}.{p}' is fed by {len(ends)} streams",
            _what_to_do(
                ends, "a port takes one stream", "join them in a mixer that feeds the port"
            ),
        )
        for (u, p), ends in fed.items()
        if len(ends) > 1
    ] + [
        (
            f"output port '{u}.{p}' feeds {len(ends)} units",
            _what_to_do(
                ends, "an outlet's stream goes to one unit", "divide the stream with a splitter"
            ),
        )
        for (u, p), ends in taken.items()
        if len(ends) > 1
    ]


def _what_to_do(ends: list[str], rule: str, instead: str) -> str:
    """The rest of a doubled port's message: the other ``ends`` of its
    connections and the remedy (``instead``, or for one connection made twice,
    to remove the repeat)."""
    named = list(dict.fromkeys(ends))
    if len(named) == 1:
        return (
            f" ({named[0]}, connected {len(ends)} times); remove the repeats from plant.connections"
        )
    fed_in = any(end.startswith("influent ") for end in named)
    how = (
        "take these out (an influent with plant.remove_influent, a unit's from plant.connections)"
        if fed_in
        else "remove these connections from plant.connections"
    )
    return f" ({', '.join(named)}); {rule}, so {how} and {instead}"


def wiring_errors(plant: Plant) -> list[str]:
    """Every input port fed more than once and every outlet consumed by more
    than one material inlet among the plant's connections, as messages. What a
    run raises (:func:`refuse_miswired`) also names the streams and the remedy."""
    return [fault for fault, _ in _doubled(plant)]


def _species_differ(one, other) -> tuple | None:
    """Where two models' concentrations cannot be read as each other's.

    ``(None, name, name)`` for two species lists, ``(species, unit, unit)`` for
    the first species in two units, ``None`` when they agree (or one is absent).
    """
    if one is None or other is None or one is other:
        return None
    if list(one.species) != list(other.species):
        return None, one.name, other.name
    for species in one.species:
        units = one.species_units.get(species, ""), other.species_units.get(species, "")
        if units_match(*units) is False:
            return species, *units
    return None


def _ends_disagree(source, target) -> str | None:
    """Why a stream cannot pass from ``source`` to ``target`` as it is."""
    differs = _species_differ(source, target)
    if differs is None:
        return None
    species, sent, read = differs
    what = (
        f"its two ends run '{sent}' and '{read}', which list different species or the same ones in another order"
        if species is None
        else f"'{species}' leaves in '{sent}' and is read in '{read}'"
    )
    return (
        f"{what}, and the stream is passed on as it is. A model was changed after they were "
        "connected: give both ends the changed copy (an influent is made again from it)."
    )


#: What to do about a translator built for other models than it connects.
_REBUILD = "Build the translator with the models it connects."


def translator_mismatch(
    translator, source_model, target_model, remedy: str = _REBUILD
) -> str | None:
    """Why ``translator`` cannot connect ``source_model`` to ``target_model``.

    A translator reads and writes species by index, converts from the units its
    models declare and may read contents from their parameters
    (:class:`~aquakin.plant.translators.ModelCheckedTranslator`). A model with
    another species list, with a species in another unit or without a content it
    needs would be read wrong, silently. ``remedy`` is the message's advice.

    Returns
    -------
    str or None
        ``None`` when it can: another *instance* with the same species and
        units, whatever its parameters' values, is one it can read.
    """
    # Each side by itself: a user's translator may state only one of its models.
    stated = []
    if isinstance(translator, SourceModelTranslator):
        stated.append(("source", translator.source_model, source_model))
    if isinstance(translator, TargetModelTranslator):
        stated.append(("target", translator.target_model, target_model))
    for side, built_for, model in stated:
        differs = _species_differ(built_for, model)
        if differs is None:
            continue
        species, built, used = differs
        if species is None:
            return (
                f"the translator's {side} model is '{built}', but the {side} of this "
                f"connection uses model '{used}' with a different species list. {remedy}"
            )
        return (
            f"the translator was built for a {side} model declaring '{species}' in "
            f"'{built}', but the {side} of this connection declares it in '{used}'. {remedy}"
        )
    if source_model is None or target_model is None:
        return None
    if isinstance(translator, ModelCheckedTranslator):
        return translator.models_problem(source_model, target_model)
    return None


def _make_again(conn, source, target) -> str:
    """The advice for a connection whose units aquakin scaled by itself (its
    user built no translator) and whose end now runs another model."""
    end = f"{conn.to_unit}.{conn.to_port}"
    differs = _species_differ(source, target)
    given = ", translator=..." if differs is not None and differs[0] is None else ""
    if conn.from_unit is None:
        name = conn.from_port
        steps = (
            f"plant.remove_influent('{name}'), then "
            f"plant.add_influent('{name}', ..., to='{end}'{given})"
        )
    else:
        steps = (
            f"remove it from plant.connections, then "
            f"plant.connect('{_feeder(conn)}', '{end}'{given})"
        )
    return (
        "The translator is the unit scaling that was added when the connection was made, "
        f"before a model was changed. Make the connection again: {steps}."
    )


def connection_model_errors(plant: Plant) -> list[str]:
    """The connections whose models no longer fit, as messages.

    :meth:`~aquakin.plant.plant.Plant.connect` checks the models a connection
    is made between. A changed copy assigned to a unit afterwards can have other
    units or species, which its translator would not see; nor would a stream
    passed on as it is, whose two ends then disagree.
    """
    problems = []
    for conn in plant.connections:
        source, target = end_models(plant, conn)
        if conn.from_unit is None:  # its concentrations are in the model it was made with
            source = plant.influents[conn.from_port].model
        if passes_on_as_is(conn.translator):
            problem = _ends_disagree(source, target)
        else:
            scaled = type(conn.translator) is UnitScalingTranslator
            remedy = _make_again(conn, source, target) if scaled else _REBUILD
            problem = translator_mismatch(conn.translator, source, target, remedy)
        if problem:
            problems.append(
                f"Connection {_feeder(conn)} -> {conn.to_unit}.{conn.to_port}: {problem}"
            )
    return problems + unreadable_channels(plant)


def refuse_miswired(plant: Plant) -> None:
    """Refuse a run over connections that would give wrong numbers.

    ``connect`` and ``add_influent`` refuse the same when a connection is made;
    ``plant.connections`` and a unit's model can be edited afterwards. Of two
    streams on one port only the last would arrive, and an outlet used twice
    would send its whole flow to each unit.

    Raises
    ------
    WiringError
        The first of :func:`wiring_errors`, with the streams (or units) and
        what to do, and :func:`connection_model_errors`.
    """
    problems = [fault + rest for fault, rest in _doubled(plant)] + connection_model_errors(plant)
    if problems:
        raise WiringError(problems[0])


def remove_influent(self: Plant, name: str) -> None:
    """Remove the influent ``name`` and its connection, so the plant has no feed there.

    Bound onto ``Plant`` as :meth:`~aquakin.plant.plant.Plant.remove_influent`.
    The influent, its wiring to the unit it fed and its display label go, and
    so do its plant parameters (a temperature offset, named constants): the
    next solve, :meth:`~aquakin.plant.plant.Plant.parameter_names` and
    ``to_spec`` see a plant built without it. The port it fed is then unfed,
    which a solve refuses like any other (``plant.check()`` lists it) until
    something else is wired there with ``connect`` or ``add_influent``.
    Deleting the entry from ``plant.influents`` instead is refused at the next
    solve, since it would leave the feed wired.

    Parameters
    ----------
    self : Plant
        The plant.
    name : str
        The influent, as given to ``add_influent``.

    Raises
    ------
    UnknownUnitError
        If the plant has no influent ``name`` (a ``KeyError``).

    Examples
    --------
    >>> plant.remove_influent("feed")
    >>> plant.add_influent("feed", other_series, to="tank.inlet")
    """
    if name not in self._influents_added:
        suffix = did_you_mean(name, list(self._influents_added))
        raise UnknownUnitError(
            f"Unknown influent '{name}'. Influents: {sorted(self._influents_added)}.{suffix}"
        )
    for held in (self._influents_added, self._influents_put, self.influents):
        held.pop(name, None)
    self.connections[:] = [
        c for c in self.connections if not (c.from_unit is None and c.from_port == name)
    ]
    self.labels.pop(name, None)
    self._structure_changed()
