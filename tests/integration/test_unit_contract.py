"""The contract every catalogue unit keeps, and a short input pulse every unit
sees (#1611, step 1).

Each unit kind of the catalogue is built from its case
(:mod:`tests.one_unit_plants`), fed a constant flow at the model's default
concentrations (no headspace gas) whose tracer (a soluble species no rate reads) is raised for
0.02 d inside a two-day window, and solved once with the pulse and once without
it. The pulse height is the plant parameter ``"<feed>.amp"``, so both runs
share one compile. A kind added to the catalogue is covered as soon as it has a
case (:func:`test_every_catalogue_kind_has_a_case`).

**Mass balance.** ``plant.mass_balance`` closes COD and N over the run with the
pulse, on saved times that are uneven: log-spaced before the pulse and every
0.001 d from its start, with a point just before each step of the influent, so
the influent is integrated exactly and every outlet's decay after the pulse is
resolved (the fastest, a 500 m3 sink tank at 20000 m3/d, has a time constant
of 0.025 d). The balance integrates its fluxes with the trapezoidal rule, so
its closure has an integration error: measured at most 1.1e-4 (the layered
settler) and 4e-5 elsewhere. A term the balance misses shows well above
:data:`CLOSURE`: leaving out the load a 0.01 d hydraulic delay holds in
transit (#1615) gives 5e-3 over this window, and counting a digester's
headspace gas in its liquid outflow (#1594) gives 5e-2.

**Outlet temperature.** Every material outlet carries a temperature at every
saved time, between the feed's and the unit's own (a heated digester's): no
unit heats or cools a stream beyond the temperatures it is given.

**The pulse.** Between the two runs, the tracer COD that left, accumulated and
left as gas differs by exactly the dose fed: what goes in comes out somewhere.
A solve that steps over the pulse misses its dose, whichever unit it is. (A
tracer that leaves through a pass-through outlet, a storage tank's bypass or
the solubles over a settler, is rebuilt from the influent at the saved times;
there the check reads the stream reconstruction, not the solve.) Measured
errors are at most 6.4e-6 of the dose.

Not checked: that every state is classed in its phase. No unit declares the
phase of its states (only a model declares its species'), so a unit's own
states (a headspace's gas, a delay's flow) cannot be read; that is step 2 of
#1611.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.utils.composition import canonical_content
from tests.one_unit_plants import (
    CASES,
    DEFAULT_FEED_Q,
    FEED_Q,
    FEED_T,
    PULSE,
    PULSE_HEIGHT,
    T_END,
    build_case,
    catalogue_kinds,
    has_no_state,
    moves_material,
    one_unit_plant,
    pulse_feed,
    tracer_of,
)

#: Relative imbalance allowed: about four times the largest measured (see the
#: module docstring).
CLOSURE = 5e-4
#: Relative error allowed in the pulse's dose, a difference of two runs'
#: totals each integrated by the trapezoidal rule on SAVED: about fifteen
#: times the largest measured.
DOSE_RTOL = 1e-4

COMPONENTS = ("COD", "N")

#: Checks a kind's case fails on a known open bug, left out until its fix
#: lands and put back by the change that merges the fix (never skipped or
#: xfailed): ``{kind: {check: why}}``.
AWAITING_FIX: dict[str, dict[str, str]] = {}

#: Kinds whose two solves take over 10 s to compile and run (measured 11-28 s:
#: the IFAS film, the digesters, the zoned tank, the layered settler); the rest
#: take 3-9 s.
SLOW = {"activated_sludge_tank", "clarifier", "digester", "headspace_digester", "ifas"}


def _saved_times() -> jnp.ndarray:
    a, b = PULSE
    eps = 1e-9
    times = np.concatenate(
        [[0.0], np.geomspace(1e-4, T_END, 120), [a - eps, b - eps], np.linspace(a, T_END, 1001)]
    )
    return jnp.asarray(np.unique(times))


SAVED = _saved_times()

#: The kinds that move material (a recorded signal has no port).
KINDS = [k for k in catalogue_kinds() if k in CASES and moves_material(build_case(k))]


def test_every_catalogue_kind_has_a_case():
    """Each catalogue kind has a case to build it from, so the contract below
    covers every kind, a new one included."""
    assert set(catalogue_kinds()) - set(CASES) == set()


def _balance(built, sol):
    return built.plant.mass_balance(sol, components=COMPONENTS, effluent_ports=built.effluents)


def check_balance(kind, built, on, without):
    """COD and N close within CLOSURE on the uneven saved times."""
    mb = _balance(built, on)
    for q in COMPONENTS:
        assert abs(mb[q].relative_imbalance) < CLOSURE, (
            f"{kind}: {q} imbalance {mb[q].relative_imbalance:.2e}\n{mb.summary()}"
        )


def check_temperature(kind, built, on, without):
    """Every material outlet has a temperature at every saved time, between the
    feed's and the unit's own (a probe has no outlet)."""
    own = [c["T"] for c in [CASES[kind].get("conditions") or {}] if "T" in c]
    low, high = min([FEED_T, *own]), max([FEED_T, *own])
    for outlet in built.outlets:
        temps = built.plant.stream(on, outlet).T
        assert temps is not None, f"{kind}: {outlet} carries no temperature"
        temps = np.broadcast_to(np.asarray(temps), on.t.shape)
        assert np.all((temps >= low - 1e-9) & (temps <= high + 1e-9)), (
            f"{kind}: {outlet} temperature {temps.min():.4f}-{temps.max():.4f} K "
            f"outside [{low}, {high}] K"
        )


def check_pulse(kind, built, on, without):
    """The tracer COD out, accumulated and gone as gas exceeds the run without
    the pulse by the dose fed, within DOSE_RTOL."""
    model = built.plant.influents[built.feeds[0]].model
    tracer = tracer_of(model)
    content = float(canonical_content(model, "COD")[model.species_index[tracer]])
    Q = FEED_Q.get(kind, DEFAULT_FEED_Q)
    dose = len(built.feeds) * PULSE_HEIGHT * (PULSE[1] - PULSE[0]) * Q * content

    def fate(sol):
        c = _balance(built, sol)["COD"]
        return c.outflow + c.accumulation + c.gas

    seen = fate(on) - fate(without)
    assert seen == pytest.approx(dose, rel=DOSE_RTOL), (
        f"{kind}: the run with the pulse carries {seen:.6g} g COD more, the dose is {dose:.6g} g"
    )


CHECKS = {"balance": check_balance, "temperature": check_temperature, "pulse": check_pulse}


@pytest.mark.parametrize(
    "kind", [pytest.param(k, marks=pytest.mark.slow) if k in SLOW else k for k in KINDS]
)
def test_the_unit_keeps_the_contract_and_sees_the_pulse(kind):
    """The kind's plant, solved with the pulse and without it, passes each check
    (:data:`CHECKS`) but those awaiting a fix (:data:`AWAITING_FIX`)."""
    built = one_unit_plant(kind, feed=pulse_feed)
    plant = built.plant
    params = plant.default_parameters()
    off = params
    for feed in built.feeds:
        off = off.at[plant.parameter_index(f"{feed}.amp")].set(0.0)
    on = plant.solve(t_span=(0.0, T_END), t_eval=SAVED, params=params)
    without = plant.solve(t_span=(0.0, T_END), t_eval=SAVED, params=off)
    for name, check in CHECKS.items():
        if name not in AWAITING_FIX.get(kind, {}):
            check(kind, built, on, without)


#: The stateless kinds that take and pass on a stream (a mixer, the splitters,
#: the ideal separators, a UV or dosing unit), read from what each declares.
STATELESS = [
    k
    for k in KINDS
    if has_no_state(unit := build_case(k)) and list(unit.input_ports) and list(unit.output_ports)
]


@pytest.mark.parametrize("kind", STATELESS)
def test_a_stateless_unit_alone_keeps_the_contract_and_sees_the_pulse(kind):
    """A stateless unit is a plant on its own (#1616): with no sink tank, solved
    with the pulse and without it, it passes each check (:data:`CHECKS`), its
    own outlets being the plant's effluents."""
    built = one_unit_plant(kind, feed=pulse_feed, sinks=False)
    plant = built.plant
    params = plant.default_parameters()
    off = params
    for feed in built.feeds:
        off = off.at[plant.parameter_index(f"{feed}.amp")].set(0.0)
    on = plant.solve(t_span=(0.0, T_END), t_eval=SAVED, params=params)
    without = plant.solve(t_span=(0.0, T_END), t_eval=SAVED, params=off)
    assert on.state.shape == (len(SAVED), 0)
    for check in CHECKS.values():
        check(kind, built, on, without)
