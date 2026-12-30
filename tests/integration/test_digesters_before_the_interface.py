"""Digested sludge that passes other units before ``ADM1toASM1`` (#2037).

The interface takes the alkalinity at the digester's pH and returns the reject
to the temperature of the digester's feed. Both must survive a mixer, a
splitter, a storage tank, a second digester and a return of sludge to the feed.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import (
    ADM1DigesterUnit,
    ADM1toASM1,
    ASM1toADM1,
    HydraulicDelayUnit,
    MixerUnit,
    Plant,
    RatioSplitter,
    SetpointSplitter,
    StorageTank,
)

Q = 100.0
FEED_T = 288.15


def _digested(adm1, **changes):
    """The model's default digester liquid with some species changed (kmol/m3)."""
    C = adm1.default_concentrations()
    for name, value in changes.items():
        C = C.at[adm1.species_index[name]].set(value)
    return C


def _plant(adm1, asm1, after=(), feeds=((Q, FEED_T),), chain=False):
    """Digesters ``d0``, ``d1``, ... each on its own ``(flow, temperature)`` feed, or
    in series on the first (``chain``), then the units ``after``, then the interface
    into the mixer ``reject``."""
    plant = Plant("digesters", time_unit="d")
    n = 2 if chain else len(feeds)
    for i in range(n):
        plant.add_unit(ADM1DigesterUnit(f"d{i}", adm1, volume=3400.0))
    for i, (flow, T) in enumerate(feeds):
        plant.add_influent(f"f{i}", adm1.influent({"X_ch": 5.0}, Q=flow, T=T), to=f"d{i}")
    if chain:
        plant.connect("d0", "d1")
    last = f"d{n - 1}.effluent"
    if len(feeds) > 1:
        plant.add_unit(MixerUnit("join", [f"in{i}" for i in range(n)], adm1))
        for i in range(n):
            plant.connect(f"d{i}", f"join.in{i}")
        last = "join.out"
    for unit in after:
        plant.add_unit(unit)
        plant.connect(last, f"{unit.name}.{unit.input_ports[0]}")
        last = f"{unit.name}.{unit.output_ports[0]}"
    plant.add_unit(MixerUnit("reject", ["in"], asm1))
    plant.connect(last, "reject.in", translator=ADM1toASM1(adm1, asm1))
    return plant


def _state(plant, liquids):
    """The plant's initial state with each digester, and each tank its effluent
    fills, holding the given liquid."""
    states = plant.states_by_unit(plant.initial_state())
    return jnp.concatenate([
        states[name] if name not in liquids
        else states[name].at[: liquids[name].size].set(liquids[name])
        for name in plant._unit_order
    ])


def _reject(plant, liquids):
    """``(alkalinity in mol/m3, temperature in K)`` of the reject."""
    out = plant.outputs_at(0.0, _state(plant, liquids))[("reject", "out")]
    return float(out.C[out.model.species_index["SALK"]]), float(out.scalars["T"])


PASSED = {
    "mixer": lambda m: MixerUnit("u", ["in"], m),
    "splitter": lambda m: RatioSplitter("u", m, output_port_ratios={"kept": 0.6, "rest": 0.4}),
    "storage tank": lambda m: StorageTank("u", m, volume=160.0, output_flow=Q),
    "delay": lambda m: HydraulicDelayUnit("u", m, tau=0.1, initial_flow=Q),
}


@pytest.mark.parametrize("unit", PASSED.values(), ids=PASSED.keys())
def test_a_unit_that_passes_the_sludge_on_changes_nothing(adm1, asm1, unit):
    """The reject is what it is with the interface on the digester itself. The
    liquid is well away from the interface's fallback pH of 7."""
    liquid = _digested(adm1, S_cat=0.01)
    direct = _plant(adm1, asm1)
    direct._build_state_layout()
    digester = direct.units["d0"]
    pH = float(digester.operating_pH(liquid, direct._params_for_unit("d0", direct.default_parameters())))
    assert pH > 7.3
    alkalinity, T = _reject(direct, {"d0": liquid})
    passed = unit(adm1)
    plant = _plant(adm1, asm1, after=[passed])
    plant._build_state_layout()
    held = {"d0": liquid}
    if passed.state_size:
        carried = liquid * digester._liquid_mask  # no headspace gas leaves the digester
        held["u"] = Q * carried if isinstance(passed, HydraulicDelayUnit) else carried
    got, got_T = _reject(plant, held)
    assert got == pytest.approx(alkalinity, rel=1e-9)
    assert got_T == pytest.approx(FEED_T, rel=1e-12)
    assert pytest.approx(FEED_T, rel=1e-12) == T


def test_two_digesters_mixed_give_the_mean_of_their_rejects(adm1, asm1):
    """Mixing conserves alkalinity and heat, so the reject of the mixed sludge is
    the flow-weighted mean of the two rejects, each with its own interface. (To
    within the carbonate, which the model's charge balance counts and the
    interface's does not: under 0.1 % of it at these digesters' pH.)"""
    feeds = ((100.0, 285.0), (300.0, 295.0))
    liquids = {"d0": _digested(adm1, S_cat=0.01), "d1": _digested(adm1)}
    each = [_reject(_plant(adm1, asm1, feeds=(feed,)), {"d0": liquids[f"d{i}"]})
            for i, feed in enumerate(feeds)]
    alkalinity, T = _reject(_plant(adm1, asm1, feeds=feeds), liquids)
    assert each[0][0] != pytest.approx(each[1][0], rel=0.05)
    assert alkalinity == pytest.approx(0.25 * each[0][0] + 0.75 * each[1][0], rel=1e-3)
    assert pytest.approx(T, rel=1e-12) == 0.25 * 285.0 + 0.75 * 295.0


def test_sludge_that_was_not_heated_counts_at_its_own_temperature(adm1, asm1):
    """Raw sludge at 280 K mixed into the digester's effluent: the reject is the
    mean of 280 K and the digester's feed, not of 280 K and 35 °C."""
    plant = Plant("bypass", time_unit="d")
    plant.add_unit(ADM1DigesterUnit("d0", adm1, volume=3400.0))
    plant.add_unit(MixerUnit("join", ["digested", "raw"], adm1))
    plant.add_unit(MixerUnit("reject", ["in"], asm1))
    plant.add_influent("f0", adm1.influent({"X_ch": 5.0}, Q=100.0, T=FEED_T), to="d0")
    plant.add_influent("raw", adm1.influent({"X_ch": 5.0}, Q=300.0, T=280.0), to="join.raw")
    plant.connect("d0", "join.digested")
    plant.connect("join", "reject.in", translator=ADM1toASM1(adm1, asm1))
    _, T = _reject(plant, {})
    assert pytest.approx(T, rel=1e-12) == 0.25 * FEED_T + 0.75 * 280.0


def test_two_digesters_in_series_return_the_reject_to_the_first_feed(adm1, asm1):
    plant = _plant(adm1, asm1, chain=True)
    assert _reject(plant, {})[1] == pytest.approx(FEED_T, rel=1e-12)


def _returning(adm1, asm1, raw, returned):
    """A digester fed ``raw`` m3/d of sludge and ``returned`` m3/d of its own effluent."""
    plant = Plant("returned", time_unit="d")
    plant.add_unit(MixerUnit("feed", ["raw", "back"], adm1))
    plant.add_unit(ADM1DigesterUnit("d0", adm1, volume=3400.0))
    plant.add_unit(SetpointSplitter(
        "split", adm1, output_port_flows={"back": returned}, remainder_port="out"
    ))
    plant.add_unit(MixerUnit("reject", ["in"], asm1))
    plant.add_influent("raw", adm1.influent({"X_ch": 5.0}, Q=raw, T=FEED_T), to="feed.raw")
    for source, to in (("feed", "d0"), ("d0", "split"), ("split.back", "feed.back")):
        plant.connect(source, to)
    plant.connect("split.out", "reject.in", translator=ADM1toASM1(adm1, asm1))
    return plant


@pytest.mark.parametrize("returned", [50.0, 900.0])
def test_sludge_returned_to_the_digesters_feed_leaves_the_reject_at_the_raw_feeds(
    adm1, asm1, returned
):
    """The raw sludge is the only feed of the loop, so its temperature is the
    reject's however much digested sludge is returned: nine times the feed here,
    which a few sweeps around the loop would not settle."""
    plant = _returning(adm1, asm1, Q, returned)
    assert _reject(plant, {})[1] == pytest.approx(FEED_T, rel=1e-7)
    feed = plant.outputs_at(0.0, plant.initial_state())[("feed", "out")]
    assert float(feed.scalars["T"]) == pytest.approx(
        (Q * FEED_T + returned * 308.15) / (Q + returned), rel=1e-10
    )


@pytest.mark.parametrize("passes", [None, 1, 3])
def test_nested_returns_leave_the_reject_at_the_raw_feeds(adm1, asm1, passes):
    """Digested sludge returned to a mixer, and from there to an earlier one, whatever
    number of recycle passes the plant is given."""
    settings = {} if passes is None else {"recycle_passes": passes}
    plant = Plant("nested", time_unit="d", **settings)
    plant.add_unit(MixerUnit("first", ["raw", "back"], adm1))
    plant.add_unit(MixerUnit("second", ["in", "back"], adm1))
    plant.add_unit(SetpointSplitter(
        "part", adm1, output_port_flows={"back": 30.0}, remainder_port="out"))
    plant.add_unit(ADM1DigesterUnit("d0", adm1, volume=3400.0))
    plant.add_unit(SetpointSplitter(
        "split", adm1, output_port_flows={"back": 50.0}, remainder_port="out"))
    plant.add_unit(MixerUnit("reject", ["in"], asm1))
    plant.add_influent("raw", adm1.influent({"X_ch": 5.0}, Q=Q, T=FEED_T), to="first.raw")
    for source, to in (("first", "second.in"), ("second", "part"), ("part.out", "d0"),
                       ("d0", "split"), ("split.back", "second.back"), ("part.back", "first.back")):
        plant.connect(source, to)
    plant.connect("split.out", "reject.in", translator=ADM1toASM1(adm1, asm1))
    assert _reject(plant, {})[1] == pytest.approx(FEED_T, rel=1e-7)


def test_a_digester_fed_only_its_own_sludge_has_no_other_feed_temperature(adm1, asm1):
    """With the raw sludge pump off nothing in the loop says what the feed's
    temperature was; the reject is then at the digester's, never a NaN."""
    plant = _returning(adm1, asm1, 0.0, 50.0)
    assert _reject(plant, {})[1] == pytest.approx(308.15, rel=1e-4)

    def temperature(y):
        return plant.outputs_at(0.0, y)[("reject", "out")].scalars["T"]

    # The digester is held at its temperature, so the loop's does not move with the state.
    np.testing.assert_allclose(jax.grad(temperature)(plant.initial_state()), 0.0, atol=1e-12)


def test_the_derivative_of_the_rejects_alkalinity_behind_a_mixer(adm1, asm1):
    """``jax.grad`` through the mixed stream's pH against a central difference."""
    plant = _plant(adm1, asm1, feeds=((100.0, 285.0), (300.0, 295.0)))
    plant._build_state_layout()
    y = _state(plant, {"d0": _digested(adm1, S_cat=0.01)})
    column = plant._state_layout["d0"][0] + adm1.species_index["S_cat"]

    def alkalinity(x):
        return plant.outputs_at(0.0, y.at[column].set(x))[("reject", "out")].C[
            asm1.species_index["SALK"]
        ]

    h = 1e-5
    difference = (alkalinity(0.01 + h) - alkalinity(0.01 - h)) / (2 * h)
    assert abs(float(difference)) > 1.0
    assert float(jax.grad(alkalinity)(0.01)) == pytest.approx(float(difference), rel=1e-6)


def test_no_flow_through_the_mixer_gives_an_empty_reject(adm1, asm1):
    """Digesters fed nothing (sludge not yet wasted) leave the mixed stream empty,
    whatever they hold: zero, with zero derivatives, rather than NaN."""
    plant = _plant(adm1, asm1, feeds=((0.0, 285.0), (0.0, 295.0)))
    y = plant.initial_state()

    def reject(y):
        return plant.outputs_at(0.0, y)[("reject", "out")].C

    np.testing.assert_array_equal(reject(y), 0.0)
    np.testing.assert_allclose(jax.jacfwd(reject)(y), 0.0, atol=1e-12)


def _alkalinity_of_stored(adm1, asm1, T, interface=None):
    """The reject's alkalinity from sludge at ``T`` that reaches the interface through a mixer."""
    plant = Plant("stored", time_unit="d")
    plant.add_unit(MixerUnit("join", ["in"], adm1))
    plant.add_unit(MixerUnit("reject", ["in"], asm1))
    sludge = adm1.influent({"S_cat": 0.06}, Q=Q, base="defaults", T=T)
    plant.add_influent("sludge", sludge, to="join.in")
    plant.connect("join", "reject.in", translator=interface or ADM1toASM1(adm1, asm1))
    out = plant.outputs_at(0.0, plant.initial_state())
    assert ("T" in out[("join", "out")].scalars) == (T is not None)
    return float(out[("reject", "out")].C[asm1.species_index["SALK"]])


@pytest.mark.parametrize("T", [None, 280.0, 298.15])
def test_cooling_the_sludge_leaves_its_alkalinity(adm1, asm1, T):
    """Cooling moves a liquid's pH, not its alkalinity, so the interface gets the pH at the
    temperature its own equilibrium constants are at."""
    warm = _alkalinity_of_stored(adm1, asm1, 308.15)
    assert _alkalinity_of_stored(adm1, asm1, T) == pytest.approx(warm, rel=1e-12)


def test_an_interface_at_another_temperature_gives_the_same_alkalinity(adm1, asm1):
    """The pH follows the interface's ``T_op``. (To within the carbonate and the
    hydroxide, which the interface's charge balance leaves out.)"""
    warm = _alkalinity_of_stored(adm1, asm1, 308.15)
    cool = _alkalinity_of_stored(adm1, asm1, 308.15, ADM1toASM1(adm1, asm1, T_op=298.15))
    assert cool == pytest.approx(warm, rel=2e-2)


@pytest.mark.parametrize("T, moves", [(None, False), (288.15, True)])
def test_a_translator_without_a_temperature_of_its_own_gets_the_streams_pH(adm1, asm1, T, moves):
    given = []

    class Recording:
        source_model = adm1
        target_model = asm1
        needs_src_pH = True

        def translate(self, C, digester_pH=None):
            given.append(float(digester_pH))
            return jnp.ones(asm1.n_species)

    for temperature in (T, 308.15):
        _alkalinity_of_stored(adm1, asm1, temperature, Recording())
    assert (abs(given[0] - given[-1]) > 0.01) == moves


def test_a_translator_from_a_model_without_pH_is_given_none(asm1):
    """ASM1 computes no pH, so a source-pH translator behind its mixer gets
    ``None`` and uses its own fallback."""
    given = []

    class Recording:
        source_model = asm1
        target_model = asm1
        needs_src_pH = True

        def translate(self, C, digester_pH=None):
            given.append(digester_pH)
            return C

    plant = Plant("no_pH", time_unit="d")
    plant.add_unit(MixerUnit("join", ["in"], asm1))
    plant.add_unit(MixerUnit("reject", ["in"], asm1))
    plant.add_influent("feed", asm1.influent({"SS": 60.0}, Q=Q), to="join.in")
    plant.connect("join", "reject.in", translator=Recording())
    out = plant.outputs_at(0.0, plant.initial_state())[("reject", "out")]
    assert float(out.C[asm1.species_index["SS"]]) == pytest.approx(60.0)
    assert given and all(pH is None for pH in given)


def _held_at(adm1, asm1, T, sludge_alkalinity=7.0):
    """A digester held at ``T`` (K) between the two interfaces, fed ASM1 sludge."""
    plant = Plant("held", time_unit="d")
    plant.add_unit(ADM1DigesterUnit("d0", adm1, volume=3400.0, conditions={"T": T}))
    plant.add_unit(MixerUnit("reject", ["in"], asm1))
    sludge = asm1.influent({"XS": 20000.0, "SNH": 30.0, "SALK": sludge_alkalinity}, Q=Q, T=FEED_T)
    plant.add_influent("sludge", sludge, to="d0", translator=ASM1toADM1(asm1, adm1))
    plant.connect("d0", "reject.in", translator=ADM1toASM1(adm1, asm1))
    return plant


HELD = (293.15, 310.15, 328.15)


@pytest.mark.parametrize("T", HELD)
def test_a_digesters_temperature_does_not_change_the_rejects_alkalinity(adm1, asm1, T):
    """The same liquid held at another temperature has another pH and the same
    alkalinity (#2207)."""
    liquid = _digested(adm1, S_cat=0.06)
    benchmark, _ = _reject(_held_at(adm1, asm1, 308.15), {"d0": liquid})
    assert benchmark == pytest.approx(153.081, abs=1e-3)
    assert _reject(_held_at(adm1, asm1, T), {"d0": liquid})[0] == pytest.approx(benchmark, rel=1e-12)


@pytest.mark.parametrize("T", HELD)
def test_a_digesters_temperature_does_not_change_the_carbon_it_is_fed(adm1, asm1, T):
    """``ASM1toADM1`` gives the digester the carbon that carries the sludge's
    alkalinity. Read from what 10 mol/m3 more alkalinity adds to the digester,
    which leaves out the gas transfer, whose rate does follow the temperature."""
    carbon = adm1.species_index["S_IC"]

    def fed(held_at):
        rates = []
        for alkalinity in (10.0, 20.0):
            plant = _held_at(adm1, asm1, held_at, alkalinity)
            rates.append(float(plant.derivative(_state(plant, {"d0": _digested(adm1)}))[carbon]))
        return (rates[1] - rates[0]) * 3400.0 / Q

    # kmol/m3: the 0.010 of alkalinity, and the dissolved CO2 that goes with it.
    assert 0.010 < fed(308.15) < 0.012
    assert fed(T) == pytest.approx(fed(308.15), rel=1e-9)


def test_the_rejects_alkalinity_has_no_derivative_by_the_digesters_temperature(adm1, asm1):
    """Also at 35 °C, where the value alone was right."""
    plant = _held_at(adm1, asm1, 308.15)
    y = _state(plant, {"d0": _digested(adm1, S_cat=0.06)})
    params, at = plant.default_parameters(), plant.parameter_index("d0.T")

    def alkalinity(T):
        out = plant.outputs_at(0.0, y, params.at[at].set(T))[("reject", "out")]
        return out.C[asm1.species_index["SALK"]]

    assert float(jax.grad(alkalinity)(308.15)) == pytest.approx(0.0, abs=1e-9)


def test_a_digester_gives_its_liquids_pH_at_another_temperature(adm1):
    """``operating_pH`` stays the pH at the digester's own temperature."""
    params, liquid = adm1.default_parameters(), _digested(adm1, S_cat=0.01)
    cool, warm = (ADM1DigesterUnit("d", adm1, volume=3400.0, conditions={"T": T}) for T in (298.15, 328.15))
    assert float(cool.operating_pH(liquid, params)) > float(warm.operating_pH(liquid, params)) + 0.3
    assert float(warm.pH_at(liquid, params, 298.15)) == pytest.approx(
        float(cool.operating_pH(liquid, params)), rel=1e-12)


@pytest.mark.parametrize("T_op", [None, 298.15])
def test_a_translator_on_a_digester_gets_the_pH_its_constants_hold_at(adm1, asm1, T_op):
    """At its ``T_op``, or at the digester's own temperature when it states none."""
    given = []

    class Recording:
        source_model = adm1
        target_model = asm1
        needs_src_pH = True

        def translate(self, C, digester_pH=None):
            given.append(float(digester_pH))
            return jnp.ones(asm1.n_species)

    interface = Recording()
    if T_op is not None:
        interface.T_op = T_op
    plant = Plant("recorded", time_unit="d")
    plant.add_unit(ADM1DigesterUnit("d0", adm1, volume=3400.0, conditions={"T": 328.15}))
    plant.add_unit(MixerUnit("reject", ["in"], asm1))
    plant.add_influent("f", adm1.influent({"X_ch": 5.0}, Q=Q, T=FEED_T), to="d0")
    plant.connect("d0", "reject.in", translator=interface)
    plant.outputs_at(0.0, plant.initial_state())
    digester = plant.units["d0"]
    expected = digester.pH_at(adm1.default_concentrations(), adm1.default_parameters(), T_op or 328.15)
    assert given[-1] == pytest.approx(float(expected), rel=1e-12)


def test_the_pH_a_subclass_states_is_the_one_the_interfaces_get(adm1, asm1):
    """A digester class of the user's own that overrides only ``operating_pH``; one that
    overrides ``pH_at`` too is asked at the interface's ``T_op``."""

    class Measured(ADM1DigesterUnit):
        def operating_pH(self, state, params):
            return jnp.asarray(6.5)

    class Both(Measured):
        def pH_at(self, state, params, T):
            return jnp.asarray(6.5 + (T - 308.15))

    interface = ADM1toASM1(adm1, asm1)
    liquid = adm1.default_concentrations()
    expected = interface.translate(liquid, digester_pH=6.5)[asm1.species_index["SALK"]]
    for kind in (Measured, Both):
        plant = Plant("own", time_unit="d")
        plant.add_unit(kind("d0", adm1, volume=3400.0))
        plant.add_unit(MixerUnit("reject", ["in"], asm1))
        plant.add_influent("f", adm1.influent({"X_ch": 5.0}, Q=Q, T=FEED_T), to="d0")
        plant.connect("d0", "reject.in", translator=interface)
        assert _reject(plant, {})[0] == pytest.approx(float(expected), rel=1e-12)
