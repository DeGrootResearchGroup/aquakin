"""Every catalogue unit gives the same answer on a day clock and an hour clock
(#1611, step 1).

Each unit kind is built from its case (:mod:`tests.one_unit_plants`) on a plant
running on days, and again on a plant running on hours with every setting the
catalogue writes per day converted (:func:`~tests.one_unit_plants.settings_on_clock`:
a flow or a kLa divided by 24, a time multiplied by 24). Both are fed the same
influent, written per day, with a tracer pulse inside the window, which the
plant converts to its clock. Over the same span of physical time every outlet
must carry the same concentrations and temperature, and the same flow once
the hourly flow is put per day. A unit constant read per day on any clock, or
an input switch moved by the wrong factor, shows here.

Each pair is two adaptive solves of one system on time axes scaled by 24, so
they agree to the solver's tolerance, not bit for bit: :data:`RTOL` is about a
decade above the plant's default ``rtol`` of ``1e-6`` relative to each
species' largest value on the outlet.

A kind with no material outlet (a controller, a sensor, a recorded signal)
has nothing to compare here.

**What surrounds a solve** (#1985, step 1): the reactors, fits and their
uncertainty, information and design, sensitivities, evaluations, balances,
result files and studies. :mod:`tests.unit_cases` holds a case for each, on one
small problem (:mod:`tests.unit_systems`), and each is run on the problem written
per day and in hours two or three ways: the times given in hours, the model
written per hour, the plant on an hour clock. Every public function and method has a
case, a test elsewhere, or a written reason, so a new one without fails.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from tests import unit_cases
from tests.one_unit_plants import (
    PULSE,
    T_END,
    build_case,
    catalogue_kinds,
    one_unit_plant,
    pulse_feed,
    settings_on_clock,
    time_power,
)
from tests.unit_systems import DAY, HOUR_CALL, HOUR_MODEL, HOUR_PLANT

#: Hours per day: the second clock.
FACTOR = 24.0
#: Agreement between the two clocks (see the module docstring).
RTOL = 1e-5

#: Kinds whose case fails on a known open bug, left out until its fix lands
#: and added back by the change that merges the fix (never skipped or xfailed).
AWAITING_FIX: dict[str, str] = {}

#: Kinds whose two solves took over 12 s (13-38 s measured: the IFAS film, the
#: digesters, the zoned tank, the clarifiers, the SBR, and the stateless units
#: with their two sink tanks); the rest take 5-12 s.
SLOW = {
    "activated_sludge_tank",
    "clarifier",
    "digester",
    "headspace_digester",
    "ideal_clarifier",
    "ifas",
    "sbr",
    "setpoint_splitter",
    "splitter",
    "thickener",
    "threshold_splitter",
}

#: Saved times (d): log-spaced over the window, and across the pulse.
SAVED = jnp.asarray(
    np.unique(np.concatenate([[0.0], np.geomspace(1e-3, T_END, 60), np.linspace(*PULSE, 5)]))
)

KINDS = [
    pytest.param(k, marks=pytest.mark.slow) if k in SLOW else k
    for k in catalogue_kinds()
    if list(build_case(k).output_ports) and k not in AWAITING_FIX
]


@pytest.mark.parametrize(
    ("text", "power"),
    [
        ("Volumetric flow rate of the feed (m³/d), per the plant's clock", -1),
        ("Lag time constant (d). Smaller is faster", 1),
        ("Gas-liquid transfer coefficient for every declared gas (1/d).", -1),
        ("Effective soluble diffusivity inside the biofilm ``D_eff`` (m^2/day).", -1),
        ("Integral time (d, on the plant's clock).", 1),
        ("Biogas outflow coefficient (m³/(d·bar)), per bar of overpressure.", -1),
        ("Tank liquid volume (m³).", 0),
        ("Dose for one log of inactivation (mJ/cm²/log).", 0),
    ],
)
def test_the_power_of_time_is_read_from_a_settings_help(text, power):
    """The test's own reading of a setting's unit, on the forms the catalogue
    writes, including one that names a unit with no time in it."""
    assert time_power(text) == power


@pytest.mark.parametrize("kind", KINDS)
def test_a_day_and_an_hour_clock_give_the_same_outlets(kind):
    day = one_unit_plant(kind, clock="d", feed=pulse_feed)
    hour = one_unit_plant(
        kind, clock="h", feed=pulse_feed, settings=settings_on_clock(kind, FACTOR)
    )
    by_day = day.plant.solve(t_span=(0.0, T_END), t_eval=SAVED)
    by_hour = hour.plant.solve(t_span=(0.0, T_END * FACTOR), t_eval=SAVED * FACTOR)
    for outlet in day.outlets:
        d = day.plant.stream(by_day, outlet)
        h = hour.plant.stream(by_hour, outlet)
        scale = np.maximum(np.max(np.abs(np.asarray(d.C)), axis=0), 1e-12)
        np.testing.assert_allclose(
            np.asarray(h.C) / scale,
            np.asarray(d.C) / scale,
            rtol=0,
            atol=RTOL,
            err_msg=f"{kind}: {outlet} concentrations differ between the clocks",
        )
        np.testing.assert_allclose(
            np.asarray(h.Q) * FACTOR,
            np.asarray(d.Q),
            rtol=RTOL,
            atol=RTOL * float(np.max(np.abs(np.asarray(d.Q)))),
            err_msg=f"{kind}: {outlet} flow per day differs between the clocks",
        )
        if d.T is not None or h.T is not None:
            np.testing.assert_allclose(
                np.asarray(h.T), np.asarray(d.T), rtol=RTOL, err_msg=f"{kind}: {outlet} T"
            )


# --- what surrounds a solve -----------------------------------------------------

#: Agreement of a case on two clocks, relative to each figure's largest value:
#: two decades above the ``rtol`` of ``1e-9`` its solves are given (one for the
#: activated-sludge plant's ``1e-8``).
CASE_RTOL = 1e-7


def _hour_systems(case):
    """The systems on an hour clock that write the case another way than days do,
    those of the fast tier and those of the slow one. A plant's third (its model
    written per hour too) compiles a second plant for much the same comparison."""
    systems = [] if case.native else [HOUR_CALL]
    systems += [HOUR_PLANT, HOUR_MODEL] if case.plant else [HOUR_MODEL]
    systems = [s for s in systems if case.day_plant is None or s.clock == "d"]
    slow = [s for s in systems if case.slow or (case.plant and s is HOUR_MODEL)]
    return [s for s in systems if s not in slow], slow


def _groups():
    """Each group of cases with its ``(case, system)`` pairs, by tier."""
    params = []
    for tier, marks in ((0, []), (1, [pytest.mark.slow])):
        found = {}
        for name, case in unit_cases.CASES.items():
            pairs = [(name, s) for s in _hour_systems(case)[tier]]
            if pairs:
                found.setdefault(case.group, []).extend(pairs)
        params += [pytest.param(pairs, id=g + "-slow" * tier, marks=marks) for g, pairs in found.items()]
    return params


def _differences(day, hour):
    """What the two answers to a case disagree on, in words."""
    if hour.keys() != day.keys():
        return [f"figures {sorted(set(day) ^ set(hour))} are in one answer only"]
    found = []
    for figure, expected in day.items():
        got = hour[figure]
        if isinstance(expected, (str, bool, type(None))):
            same = got == expected
        else:
            expected, got = np.asarray(expected, dtype=float), np.asarray(got, dtype=float)
            size = np.max(np.abs(np.nan_to_num(expected)), initial=0.0)
            same = got.shape == expected.shape and np.allclose(
                got, expected, rtol=0, atol=CASE_RTOL * size, equal_nan=True)
        if not same:
            found.append(f"{figure}: {expected} by day, {got} by hour")
    return found


@pytest.mark.parametrize("pairs", _groups())
def test_a_calculation_gives_the_same_answer_on_an_hour_clock(pairs):
    found = [
        f"{name} on {system.name}: {difference}"
        for name, system in pairs
        for difference in _differences(
            unit_cases.answer(name, DAY), unit_cases.answer(name, system))
    ]
    assert found == []


def test_every_public_calculation_has_a_case_or_a_reason():
    """A public function or method with no case, no test elsewhere and no reason is
    named here, and so is an entry whose name or test no longer exists."""
    names = set(unit_cases.public_calculations())
    cases = {c.partition(" (")[0] for case in unit_cases.CASES.values() for c in case.covers}
    reasons = [n for listed in unit_cases.REASONS.values() for n in listed.split()]
    listed = [*reasons, *unit_cases.ELSEWHERE, *unit_cases.OPEN]
    assert sorted(names - cases - set(listed)) == []
    assert sorted(set(listed) - names) == [], "listed, but not public"
    assert sorted(set(listed) & cases) == [], "has a case, so it needs no reason"
    assert len(listed) == len(set(listed)), "listed twice"
    tests = Path(__file__).parents[1]
    for test in unit_cases.ELSEWHERE.values():
        file, _, function = test.partition("::")
        assert f"def {function}(" in (tests / file).read_text(encoding="utf-8"), test
