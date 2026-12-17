"""Property-based tests: a spec written by ``Plant.to_spec`` reads back as written.

``test_plant_spec.py`` checks the round trip on a few hand-built plants. Here the
catalogue drives it: for each unit kind, Hypothesis draws values for the kind's
optional settings (every setting of a type it can generate), the unit goes
through ``Plant.from_spec``, and the spec ``Plant.to_spec`` writes must

- hold every drawn value unchanged: a reader that ignores a setting, or a writer
  that drops or rewrites one, shows up as a default or a different value (a
  setting written only when set may be absent at its default);
- read back to itself: building from the written spec and writing again gives
  the same spec, so a second save never changes a project file.

A drawn combination the unit refuses (a negative volume, two ports with one
name, two of a group of which exactly one may be set) is not a round-trip
question; such examples are rejected, and only for the
:class:`~aquakin.plant.spec.SpecError` that ``from_spec`` raises for them.
"""

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from aquakin.plant import Plant
from aquakin.plant.catalog import applies, unit_kind, unit_kinds
from aquakin.plant.spec import SpecError
from tests.catalog_cases import BUILDABLE, MODEL_FILES

# The one kind BUILDABLE leaves out: a dosing unit needs a reagent and one of a
# flow, a setpoint or a flow signal.
_BASES = {
    **BUILDABLE,
    "dosing": {
        "reagent": {"model": "asm1", "label": "carbon", "composition": {"SS": 400000.0}},
        "flow": 2.0,
    },
}

# Identifiers for drawn port names, chosen so two drawn names can collide (which
# the unit must refuse) and none collides with a default port by accident.
_PORT_NAMES = st.sampled_from(["a", "b", "feed", "sludge_2"])

_EXPRESSIONS = st.sampled_from(["1000 + 100*sin(2*pi*t)", "500*(1 + step(t - 0.5))"])


def _number(setting):
    """A finite positive number near the setting's default, a fraction when the
    default is one, or a percentage."""
    d = setting.default
    if "percent" in setting.name:
        return st.floats(0.0, 100.0)
    if d == "inf":
        return st.one_of(st.just("inf"), st.floats(1.0, 1e4))
    if isinstance(d, (int, float)) and not isinstance(d, bool) and 0.0 < d < 1.0:
        return st.floats(0.01, 0.99)
    if isinstance(d, (int, float)) and not isinstance(d, bool) and d > 0.0:
        return st.floats(0.25, 4.0).map(lambda f, d=float(d): d * f)
    return st.floats(0.0, 100.0)


_STRATEGIES = {
    "number": _number,
    "integer": lambda s: st.integers(1, 20),
    "boolean": lambda s: st.booleans(),
    "choice": lambda s: st.sampled_from(s.choices),
    "scheduled_number": lambda s: st.one_of(_number(s), _EXPRESSIONS),
    "port_name": lambda s: _PORT_NAMES,
    "port_names": lambda s: st.lists(_PORT_NAMES, min_size=1, max_size=3, unique=True),
}


# Settings whose catalogue type is too general to draw from (any string, any
# units mapping), drawn from values the kind accepts: an influent's own clock
# and declared units, which a constant pattern must keep across a second save.
# The drawn plant runs on its model's days, and a clock that is the plant's own
# is written as unset (the same feed), so only other clocks are drawn.
_SETTING_STRATEGIES = {
    ("influent", "time_unit"): st.sampled_from(["h", "min"]),
    ("influent", "units"): st.sampled_from(
        [{"t": "h"}, {"Q": "L/s"}, {"SS": "kg/m3"}, {"t": "min", "Q": "m3/h"}]
    ),
}


def _strategy(kind, setting):
    """The strategy a kind's setting is drawn from, or ``None`` when none is."""
    if (kind, setting.name) in _SETTING_STRATEGIES:
        return _SETTING_STRATEGIES[kind, setting.name]
    make = _STRATEGIES.get(setting.type)
    return None if make is None else make(setting)


def _drawable(kind):
    """The optional settings of a kind whose values can be drawn: not one the
    base already sets, nor another member of a group of which the base sets
    exactly one (the unit refuses two), nor one that does not apply in the
    base's mode (an SBR's holding-volume settings outside ``feed: storage``)."""
    k, base = unit_kind(kind), _BASES[kind]
    taken = set(base) | {n for group in k.exactly_one_of if set(group) & set(base) for n in group}
    return [
        s
        for s in k.settings
        if not s.required
        and _strategy(kind, s) is not None
        and s.name not in taken
        and applies(s.when, base)
    ]


def _spec(kind, settings):
    model_names = {settings.get("model")} | {
        settings.get("reagent", {}).get("model") if isinstance(settings.get("reagent"), dict) else None
    }
    models = {
        name: {"source": MODEL_FILES.get(name, "shipped")} for name in model_names if name is not None
    }
    units = {"u": {"kind": kind, **settings}}
    connections = []
    if kind == "influent":  # an influent must feed one unit input
        units["mix"] = {"kind": "mixer", "model": settings["model"]}
        connections = ["u.out -> mix.in1"]
    return {"format": 2, "name": "drawn", "models": models, "units": units, "connections": connections}


def _same(written, drawn):
    """Whether a written value is the drawn one (``2`` and ``2.0`` are one number)."""
    if isinstance(drawn, float) and isinstance(written, int) and not isinstance(written, bool):
        return float(written) == drawn
    return written == drawn


def _round_trip(kind, data):
    drawable = _drawable(kind)
    chosen = data.draw(st.lists(st.sampled_from(drawable), unique_by=lambda s: s.name)) if drawable else []
    drawn = {s.name: data.draw(_strategy(kind, s), label=s.name) for s in chosen}
    # An influent's units["t"] sets its clock and wins over time_unit, so with
    # both drawn the writer keeps the one that applies: no round-trip question.
    assume(not ("time_unit" in drawn and "t" in (drawn.get("units") or {})))
    try:
        plant = Plant.from_spec(_spec(kind, {**_BASES[kind], **drawn}))
    except SpecError:
        assume(False)
    written = plant.to_spec()
    entry = written["units"]["u"]
    # A setting written only when set (``size_parameters``) is left out at its
    # default, so a saved plant that never set it keeps its fingerprint.
    omitted = {s.name: s.default for s in chosen if s.written_when_set}
    for name, value in drawn.items():
        wrote = entry[name] if name not in omitted else entry.get(name, omitted[name])
        assert _same(wrote, value), f"{kind}.{name}: drew {value!r}, wrote {wrote!r}"
    assert Plant.from_spec(written).to_spec() == written


# A kind built on a model file reads and fingerprints the file on every build
# (the plant-wide model is a large YAML), so it draws a fifth as many examples.
_FILE_MODEL_KINDS = sorted(k for k, base in _BASES.items() if base.get("model") in MODEL_FILES)


@pytest.mark.parametrize("kind", sorted(set(unit_kinds()) - set(_FILE_MODEL_KINDS)))
@given(data=st.data())
def test_a_unit_spec_reads_back_as_written(kind, data):
    """Every drawn optional setting survives ``from_spec`` then ``to_spec``
    unchanged, and the written spec reads back to itself."""
    _round_trip(kind, data)


@pytest.mark.parametrize("kind", _FILE_MODEL_KINDS)
@settings(max_examples=max(1, settings().max_examples // 5))
@given(data=st.data())
def test_a_unit_spec_on_a_model_file_reads_back_as_written(kind, data):
    """The same round trip for a kind whose model is read from a file."""
    _round_trip(kind, data)
