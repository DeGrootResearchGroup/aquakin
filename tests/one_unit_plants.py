"""A plant around one unit of each catalogue kind, for the contract tests that
must hold for every unit (``tests/integration/test_unit_contract.py`` and
``test_unit_clock_invariance.py``).

:func:`one_unit_plant` builds the unit from the settings :mod:`tests.catalog_cases`
gives each kind (:data:`CASES`), adds it to a plant on the given clock and
feeds every input port its own influent, so a unit added to the catalogue later
is covered as soon as it has a case. The layout around the unit follows from
what the unit declares, never from its kind:

- a unit with input ports and no output ports (a controller or a sensor, which
  reads a stream as a tap) senses a well-mixed buffer tank the feed enters;
- a unit with no state of its own has a sink tank on each outlet, so the solve
  carries what it passes on through a state (``sinks=False`` leaves it alone);
- every other unit is fed directly and its outlets are the plant's effluents.
"""

import re
from dataclasses import dataclass

import aquakin
from aquakin.plant import CSTRUnit, Plant
from aquakin.plant.catalog import build_unit, load_model_file, unit_kind, unit_kinds
from aquakin.plant.influent import InfluentExpression
from aquakin.plant.units import UnitGroup, unit_model
from aquakin.utils.composition import canonical_content
from tests.catalog_cases import BUILDABLE, MODEL_FILES

#: The temperature every feed carries (K): 5 K below the units' own, so an
#: outlet temperature shows whether it came from the feed or the unit.
FEED_T = 288.15

#: Feed flow (m3/d) of a unit with no case of its own in FEED_Q: above the
#: clarifiers' fixed underflow (18000) and the threshold splitter's limit (1000),
#: so every outlet carries flow.
DEFAULT_FEED_Q = 20000.0

#: Feed flow (m3/d) where the default would not fit the unit's case: the SBR
#: case decants 50 m3 per 0.2 d cycle, so it takes 250 m3/d continuously.
FEED_Q = {"sbr": 250.0}

#: The settings each kind is built from: the catalogue cases, plus the dosing
#: unit (which they leave out, needing a reagent and a dose) and an SBR fed
#: continuously, whose feed need not follow its fill schedule.
CASES = {
    **{k: v for k, v in BUILDABLE.items() if k != "influent"},
    "dosing": {
        "reagent": {"model": "asm1", "label": "carbon", "composition": {"SS": 400000.0}},
        "flow": 2.0,
    },
    "sbr": {
        **BUILDABLE["sbr"],
        "feed": "continuous",
        "feed_flow": None,
        "decant_flow": 500.0,
    },
}

#: A buffer or sink tank's volume (m3): small beside the units', so it adds
#: little inventory to a balance, but a retention time well above zero.
TANK_VOLUME = 500.0


def catalogue_kinds() -> list[str]:
    """Every unit kind of the catalogue except the influent (the feed itself)."""
    return sorted(k for k in unit_kinds() if k != "influent")


def case_models(models: dict | None = None) -> dict:
    """The models a case's settings may name beyond the shipped ones
    (:data:`MODEL_FILES`), with ``models`` standing in for any of those names
    (a variant of a shipped model, under the shipped model's name)."""
    return {**{k: load_model_file(v) for k, v in MODEL_FILES.items()}, **(models or {})}


def stream_model_of(unit, settings: dict, models: dict | None = None):
    """The model of the streams ``unit`` takes: its own, or for a unit group
    (whose members hold the model) the one its settings name."""
    if not isinstance(unit, UnitGroup):
        return unit_model(unit)
    name = settings["model"]
    known = case_models(models)
    return known[name] if name in known else aquakin.load_model(name)


def build_case(kind: str, settings: dict | None = None, models: dict | None = None):
    """The unit ``u`` of ``kind``, from its case or the ``settings`` given;
    ``models`` stand in for the models the settings name (:func:`case_models`)."""
    settings = CASES[kind] if settings is None else settings
    return build_unit(kind, "u", settings, models=case_models(models))


def moves_material(unit) -> bool:
    """Whether the unit has a material port; one with none (a recorded signal)
    moves no material, so no balance, outlet or pulse applies to it."""
    return bool(list(unit.input_ports) or list(unit.output_ports))


# --- The plant's clock -----------------------------------------------------

#: A unit named in a setting's help, per the catalogue's convention that each
#: setting names its unit, per day on the plant's clock (``(m³/d)``, ``(1/d)``,
#: ``(m^2/day)``, ``(m³/(d·bar))``, then ``(d)``): a per-day rate, then a time.
_PER_DAY = re.compile(r"/\(?d(ay)?\b")
_DAYS = re.compile(r"\(d[,)]")


def time_power(help_text: str) -> int:
    """The power of time in the unit a catalogue setting's help names: -1 for a
    rate per day (a flow, a kLa), +1 for a time in days, 0 for neither.

    The catalogue declares no setting's dimension, so this reads the unit its
    help gives, which the catalogue writes per day on the plant's clock.
    """
    if _PER_DAY.search(help_text):
        return -1
    if _DAYS.search(help_text):
        return 1
    return 0


def _on_clock(value, power: int, factor: float, fields=None):
    """``value`` (a setting's value written per day) on a clock ``factor``
    of its units to the day; records and tagged mappings field by field."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if fields is not None:
        if isinstance(value, list):
            return [_record_on_clock(r, fields, factor) for r in value]
        return _record_on_clock(value, fields[value["kind"]], factor)
    if isinstance(value, dict):
        return {k: _on_clock(v, power, factor) for k, v in value.items()}
    return value * factor**power


def _record_on_clock(record: dict, fields: list, factor: float) -> dict:
    by_name = {f["name"]: f for f in fields}
    return {
        k: v if k == "kind" else _on_clock(v, time_power(by_name[k]["help"]), factor)
        for k, v in record.items()
    }


def settings_on_clock(kind: str, factor: float) -> dict:
    """The kind's case settings written on a clock with ``factor`` of its units
    per day (24 for hours): each per-day rate times ``1 / factor``, each time in
    days times ``factor``, as the help of the setting names its unit."""
    by_name = {s.name: s for s in unit_kind(kind).settings}
    return {
        name: _on_clock(value, time_power(by_name[name].help), factor, by_name[name].fields)
        for name, value in CASES[kind].items()
    }


# --- The plant ---------------------------------------------------------------


@dataclass
class OneUnitPlant:
    """A plant around one catalogue unit, and where to read it."""

    plant: Plant
    unit: object
    #: The unit's material outlets, as ``"u.<port>"`` (none for a probe).
    outlets: list
    #: The plant's influents, by name.
    feeds: list
    #: Where material leaves the plant: the unit's outlets, else the sink or
    #: buffer tanks' (a probe's tap does not take the buffer's outflow).
    effluents: list


def is_probe(unit) -> bool:
    """A unit that reads a stream without passing one on: inputs, no outputs."""
    return bool(list(unit.input_ports)) and not list(unit.output_ports)


def has_no_state(unit) -> bool:
    """A stateless unit (a mixer, a splitter); a unit group has its members'."""
    return not isinstance(unit, UnitGroup) and unit.state_size == 0


def one_unit_plant(
    kind, *, clock="d", feed=None, settings=None, sinks=True, models=None
) -> OneUnitPlant:
    """A plant on ``clock`` around one unit ``u`` of ``kind``.

    Parameters
    ----------
    kind : str
        A catalogue kind with a case in :data:`CASES`.
    clock : str
        The plant's time unit.
    feed : callable, optional
        ``feed(model, Q) -> influent`` for each input port, ``Q`` in m3/d;
        :func:`default_feed` by default.
    settings : dict, optional
        The unit's settings, on ``clock``; :data:`CASES` by default.
    sinks : bool
        Whether a stateless unit drains into sink tanks (so the solve carries
        its outflow through a state); ``False`` leaves it alone in the plant.
    models : dict, optional
        Models standing in for those the settings name, by name
        (:func:`case_models`).
    """
    settings = CASES[kind] if settings is None else settings
    Q = FEED_Q.get(kind, DEFAULT_FEED_Q)
    feed = default_feed if feed is None else feed
    unit = build_case(kind, settings, models)
    model = stream_model_of(unit, settings, models)
    plant = Plant(f"one_{kind}", time_unit=clock)
    plant.add_unit(unit)
    feeds = []
    if is_probe(unit):
        plant.add_unit(_tank("buffer", model))
        feeds.append("feed")
        plant.add_influent("feed", feed(model, Q), to="buffer.in")
        for port in unit.input_ports:
            plant.connect("buffer.out", f"u.{port}")
        return OneUnitPlant(plant, unit, [], feeds, ["buffer.out"])
    for i, port in enumerate(unit.input_ports):
        feeds.append(f"feed{i}")
        plant.add_influent(f"feed{i}", feed(model, Q), to=f"u.{port}")
    outlets = [f"u.{port}" for port in unit.output_ports]
    if not (sinks and has_no_state(unit)):
        return OneUnitPlant(plant, unit, outlets, feeds, outlets)
    for port in unit.output_ports:
        plant.add_unit(_tank(f"sink_{port}", model))
        plant.connect(f"u.{port}", f"sink_{port}.in")
    return OneUnitPlant(plant, unit, outlets, feeds, [f"sink_{p}.out" for p in unit.output_ports])


def _tank(name, model):
    return CSTRUnit(
        name=name,
        model=model,
        volume=TANK_VOLUME,
        input_port_names=["in"],
        conditions={"T": FEED_T} if "T" in model.condition_units else {},
    )


# --- A tracer pulse ----------------------------------------------------------

#: The pulse: on from PULSE[0] to PULSE[1] (d), inside a window of T_END days.
PULSE = (1.0, 1.02)
T_END = 2.0
#: The pulse's height above the feed's default tracer concentration, in the
#: tracer's unit: the constant ``amp`` of each feed, the plant parameter
#: ``"<feed>.amp"``, so the run without the pulse (``amp = 0``) reuses the
#: compiled solve.
PULSE_HEIGHT = 1000.0


def tracer_of(model) -> str:
    """A tracer of ``model``: a soluble species carrying COD that no rate reads
    and that no gas phase exchanges, so a pulse of it changes nothing else and
    its own fate is linear in its dose."""
    read = set().union(*(ast.species() for ast in model.rate_asts))
    gases = {g.species for g in model.gases.entries} if model.gases is not None else set()
    cod = canonical_content(model, "COD")
    for i, s in enumerate(model.species):
        if model.species_phases[s] == "soluble" and s not in read | gases and cod[i] > 0:
            return s
    raise ValueError(f"model '{model.name}' has no inert soluble species to trace")


def feed_composition(model) -> dict:
    """The model's default concentrations of every species a liquid feed can
    carry: those in a gas phase (a digester's headspace) are left out."""
    values = (float(c) for c in model.default_concentrations())
    return {
        s: c
        for s, c in zip(model.species, values, strict=True)
        if c != 0.0 and model.species_phases[s] != "gas"
    }


def default_feed(model, Q):
    """A constant feed of ``Q`` m3/d at :func:`feed_composition` and :data:`FEED_T`."""
    return model.influent(feed_composition(model), Q=Q, T=FEED_T)


def pulse_feed(model, Q):
    """:func:`default_feed` with its tracer raised by ``amp`` from PULSE[0]
    to PULSE[1]."""
    composition = feed_composition(model)
    tracer = tracer_of(model)
    a, b = PULSE
    defaults = {tracer: composition.get(tracer, 0.0)}
    composition[tracer] = f"{defaults[tracer]!r} + amp*(step(t - {a!r}) - step(t - {b!r}))"
    return InfluentExpression(
        model, Q=Q, composition=composition, T=FEED_T, constants={"amp": PULSE_HEIGHT}
    )
