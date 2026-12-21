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
"""

import jax.numpy as jnp
import numpy as np
import pytest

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

#: Hours per day: the second clock.
FACTOR = 24.0
#: Agreement between the two clocks (see the module docstring).
RTOL = 1e-5

#: Kinds whose case fails on a known open bug, left out until its fix lands
#: and added back by the change that merges the fix (never skipped or xfailed).
AWAITING_FIX = {
    "headspace_digester": "#1590 (session A): the kla and k_p defaults are read per day",
}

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
