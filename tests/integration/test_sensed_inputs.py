"""What a controller senses is the concentration it names (``SensedUnit``).

The plant computes its control signals before its stream sweep, so a
controller's measured stream is the sensor's outlet evaluated from the sensor's
state (``sensed_concentration``). Each sensed unit declares the species whose
outlet concentration its state fixes without its feed; a controller reading any
other species is refused when the plant is built (``check_sensed_inputs``).

Checked here:

- for every sensed unit and configuration, the outlet evaluated from the state
  equals the swept outlet, for every declared species, under random states and
  feeds (so no declaration is wider than the truth);
- on small plants, the signal the bus publishes equals the controller's own law
  applied to the swept outlet it is wired to, for sensors whose state is not
  their outlet concentration (a Takács settler holding its solubles, a
  hydraulic delay holding loads, an MBR permeate);
- a controller reading a species its sensor's state does not determine is
  refused by name: a DO loop on a settler without soluble holdup, an expression
  law on a mixer.
"""

import re

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import (
    Aeration,
    CSTRUnit,
    DosingUnit,
    ExpressionController,
    HydraulicDelayUnit,
    MBRUnit,
    MixerUnit,
    Plant,
    PrimaryClarifier,
    Reagent,
    StorageTank,
    TakacsClarifier,
)
from aquakin.plant.errors import UnknownPortError, WiringError
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.units import SensedUnit, sensed_concentration

_PARTS = ["XI", "XS", "XB_H", "XB_A", "XP", "XND"]


def _sbr(net, settling, **kw):
    from aquakin.plant.sbr import SBRPhase, SBRUnit

    phases = [
        SBRPhase("fill", 1.0, feed=True),
        SBRPhase("react", 2.0, kla=200.0),
        SBRPhase("settle", 0.5, settle=True),
        SBRPhase("decant", 0.5, decant=True),
    ]
    return SBRUnit(
        "u",
        net,
        phases,
        full_volume=1000.0,
        feed_flow=500.0,
        decant_flow=800.0,
        settling=settling,
        particulate_species=_PARTS,
        conditions={"T": 293.15},
        **kw,
    )


def _sensed_units(net, adm1):
    """``{label: unit}``: each sensed unit, in every configuration that changes
    what it declares."""
    from aquakin.plant import ADM1DigesterUnit, IFASUnit
    from aquakin.plant.settling import InterfaceSettling, LayeredSettling

    units = {
        "digester": ADM1DigesterUnit(name="u", model=adm1, volume=3400.0),
        "ifas": IFASUnit(
            "u",
            net,
            volume=1000.0,
            input_port_names=["in"],
            specific_surface_area=500.0,
            fill_fraction=0.5,
            biofilm_thickness=8e-4,
            n_layers=4,
            aeration=Aeration(kla=200.0),
            conditions={"T": 293.15},
        ),
        "sbr_interface": _sbr(net, InterfaceSettling(v_settle=400.0, area=200.0), feed="batch"),
        "sbr_layered": _sbr(
            net, LayeredSettling(n_layers=5, v_settle=400.0, area=200.0), feed="batch"
        ),
        "sbr_storage": _sbr(
            net, InterfaceSettling(v_settle=400.0, area=200.0), feed="storage", storage_volume=800.0
        ),
        "cstr": CSTRUnit("u", net, 1000.0, ["in"], conditions={"T": 293.15}),
        "mbr": MBRUnit(
            "u",
            net,
            volume=1000.0,
            aeration=Aeration(kla=240.0),
            waste_flow=20.0,
            particulate_species=_PARTS,
            conditions={"T": 293.15},
        ),
        "storage": StorageTank(name="u", model=net, volume=160.0),
        "primary": PrimaryClarifier(name="u", model=net, volume=900.0),
        "delay": HydraulicDelayUnit(
            name="u",
            model=net,
            tau=0.01,
            initial_flow=500.0,
            initial_concentrations=net.default_concentrations(),
        ),
    }
    for mode in ("lumped_tss", "per_species"):
        for holdup in (False, True):
            units[f"takacs_{mode}_holdup{holdup}"] = TakacsClarifier(
                name="u",
                model=net,
                area=1500.0,
                height=4.0,
                underflow_Q=1.8e4,
                soluble_holdup=holdup,
                composition_mode=mode,
            )
    return units


_LABELS = [
    "cstr",
    "mbr",
    "storage",
    "primary",
    "delay",
    "digester",
    "ifas",
    "sbr_interface",
    "sbr_layered",
    "sbr_storage",
] + [f"takacs_{m}_holdup{h}" for m in ("lumped_tss", "per_species") for h in (False, True)]


@pytest.mark.parametrize("label", _LABELS)
def test_the_outlet_from_the_state_is_the_swept_outlet_for_every_declared_species(
    asm1, adm1, label
):
    """For random states and random feeds, ``sensed_concentration`` equals the
    outlet ``compute_outputs`` gives with the real feed, exactly, on every
    species the unit declares for that port."""
    from aquakin.plant.streams import Stream

    unit = _sensed_units(asm1, adm1)[label]
    assert isinstance(unit, SensedUnit)
    model = unit.model
    rng = np.random.default_rng(0)
    base = np.asarray(unit.initial_state())
    index = model.species_index
    for _ in range(3):
        state = jnp.asarray(np.abs(base) * rng.uniform(0.5, 1.5, base.shape) + 1e-3)
        inputs = {
            p: Stream(
                Q=jnp.asarray(rng.uniform(1e3, 3e4)),
                C=jnp.asarray(rng.uniform(0.0, 50.0, model.n_species)),
                model=model,
            )
            for p in unit.input_ports
        }
        t = float(rng.uniform(0.0, 4.0))  # any phase of an SBR cycle
        swept = unit.compute_outputs(t, state, inputs, None, {})
        for port in unit.output_ports:
            idx = [index[sp] for sp in sorted(unit.sensed_species(port))]
            C = sensed_concentration(unit, port, t, state, None, {})
            np.testing.assert_array_equal(np.asarray(C)[idx], np.asarray(swept[port].C)[idx])


def test_the_declarations_name_what_each_outlet_holds(asm1, adm1):
    """The declared species, against the units' physics: a well-mixed tank
    every species; a storage tank's bypass and a settler that neither holds its
    solubles nor keeps a per-species blanket nothing; a primary clarifier its
    solubles; a settler with the holdup its solubles."""
    units = _sensed_units(asm1, adm1)
    every = frozenset(asm1.species)
    solubles = every - frozenset(PrimaryClarifier.settling_species)
    takacs_solubles = every - frozenset(units["takacs_per_species_holdupTrue"].particulate_species)
    assert units["cstr"].sensed_species("out") == every
    assert units["mbr"].sensed_species("permeate") == every
    assert units["storage"].sensed_species("out") == every
    assert units["storage"].sensed_species("bypass") == frozenset()
    assert units["primary"].sensed_species("effluent") == solubles
    assert units["takacs_lumped_tss_holdupFalse"].sensed_species("overflow") == frozenset()
    assert units["takacs_lumped_tss_holdupTrue"].sensed_species("overflow") == takacs_solubles
    assert units["takacs_per_species_holdupTrue"].sensed_species("underflow") == every


# ----- small plants: the bus value against the controller on the swept outlet -----


def _feed(net):
    return InfluentSeries.constant(net, Q=2.0e4, SS=60.0, SNH=30.0, XB_H=200.0, SO=1.0)


def _aerated_tank(net, sensor):
    return CSTRUnit(
        "tank",
        net,
        1000.0,
        ["in"],
        conditions={"T": 293.15},
        aeration=Aeration(do_setpoint=2.0, sensor=sensor, do_sat=8.0, Kp=25.0),
    )


def _bus_and_swept_law(plant, consumer, source, port):
    """The signal ``consumer`` publishes on the bus, and the same controller's
    law fed the swept outlet ``source.port``, at a perturbed initial state."""
    y = plant.initial_state()
    y = y * (1.0 + 0.1 * jnp.sin(jnp.arange(y.size)))  # off the defaults, deterministic
    params = plant.default_parameters()
    bus = plant.signals_at(0.0, y, params)
    swept = plant.outputs_at(0.0, y, params)[(source, port)]
    unit = plant.units[consumer]
    off, n = plant._state_layout[consumer]
    law = unit.signal_outputs(
        0.0, y[off : off + n], {"measured": swept}, plant._params_for_unit(consumer, params), {}
    )
    (name,) = law
    return float(bus[name]), float(law[name])


def _settler_plant(net, holdup):
    plant = Plant("settled", time_unit="d")
    plant.add_unit(_aerated_tank(net, "settler"))
    plant.add_unit(
        TakacsClarifier(
            name="settler",
            model=net,
            area=1500.0,
            height=4.0,
            underflow_Q=1.8e4,
            soluble_holdup=holdup,
        )
    )
    plant.add_influent("feed", _feed(net), to="tank.in")
    plant.connect("tank.out", "settler")
    return plant


def test_a_do_loop_on_a_settler_holding_its_solubles_reads_the_effluent_do(asm1):
    """With ``soluble_holdup`` the settler's top layer holds the effluent SO, so
    the loop is accepted and reads exactly the overflow's swept SO (the raw
    state it read before was a layer's TSS)."""
    bus, law = _bus_and_swept_law(
        _settler_plant(asm1, True), "tank_aeration", "settler", "overflow"
    )
    assert bus == law


def test_a_do_loop_on_a_settler_without_holdup_is_refused(asm1):
    """Without the holdup the effluent SO is the feed's, which the bus cannot
    see: refused, naming the species, the outlet and what the settler can supply."""
    plant = _settler_plant(asm1, False)
    with pytest.raises(
        WiringError,
        match=r"reads \['SO'\] from 'settler.overflow', but from "
        r"its own state 'settler' sets only \['XB_A'",
    ):
        plant.initial_state()


def test_a_loop_on_a_hydraulic_delay_reads_its_outlet_concentration(asm1):
    """A delay holds loads ``Q*C``, not concentrations: the bus reads its outlet
    concentration, the swept one, not the load."""
    plant = Plant("delayed", time_unit="d")
    plant.add_unit(_aerated_tank(asm1, "delay"))
    plant.add_unit(
        HydraulicDelayUnit(
            name="delay",
            model=asm1,
            tau=0.01,
            initial_flow=500.0,
            initial_concentrations=asm1.default_concentrations(),
        )
    )
    plant.add_influent("feed", _feed(asm1), to="tank.in")
    plant.connect("tank.out", "delay")
    bus, law = _bus_and_swept_law(plant, "tank_aeration", "delay", "out")
    assert bus == law


def test_an_expression_law_on_an_mbr_permeate_reads_the_permeate(asm1):
    """A law on the permeate's heterotrophs reads the permeate (rejected by the
    membrane), not the bulk liquor."""
    plant = Plant("membrane", time_unit="d")
    plant.add_unit(
        MBRUnit(
            "mbr",
            asm1,
            volume=1000.0,
            aeration=Aeration(kla=240.0),
            waste_flow=20.0,
            particulate_species=_PARTS,
            conditions={"T": 293.15},
        )
    )
    plant.add_unit(ExpressionController("c", model=asm1, signal_name="u", law="[XB_H]"))
    plant.add_influent("feed", _feed(asm1), to="mbr.feed")
    plant.connect("mbr.permeate", "c.measured")
    bus, law = _bus_and_swept_law(plant, "c", "mbr", "permeate")
    bulk = float(plant.initial_state()[asm1.species_index["XB_H"]])
    assert bus == law
    assert bulk > 1.0 and abs(law) < 1e-3 * bulk  # the permeate, not the bulk


def test_an_expression_law_on_a_mixer_is_refused_by_name(asm1):
    """A mixer passes its feed through, so nothing of it can be sensed: a clear
    error, not an IndexError from inside the solve."""
    plant = Plant("mixed", time_unit="d")
    plant.add_unit(MixerUnit("mix", ["a"], asm1))
    plant.add_unit(ExpressionController("c", model=asm1, signal_name="u", law="[SNH]"))
    plant.add_influent("feed", _feed(asm1), to="mix.a")
    plant.connect("mix.out", "c.measured")
    with pytest.raises(
        WiringError,
        match=r"reads \['SNH'\] from 'mix.out', but 'mix' "
        r"\(MixerUnit\) does not set",
    ):
        plant.initial_state()


# ----- what is read, and from where ---------------------------------------------------


class _Reader:
    """A signal producer of the user's own that does not say which species it
    reads, so the plant takes it to read every species of its sensed stream."""

    def __init__(self, model):
        self.name, self.model = "reader", model
        self.input_ports, self.output_ports = ["measured"], []
        self.signal_names = ("r",)

    state_size = 0

    def initial_state(self):
        return jnp.zeros(0)

    def state_names(self):
        return ()

    def compute_outputs(self, t, state, inputs, params, signals=None):
        return {}

    def flow_outputs(self, input_flows, params, ctx=None):
        return {}

    def rhs(self, t, state, inputs, params, signals=None):
        return jnp.zeros(0)

    def signal_outputs(self, t, state, inputs, params, signals=None):
        return {"r": inputs["measured"].C[0]}


def test_a_producer_that_does_not_declare_its_reads_reads_every_species(asm1):
    """Sensing a primary clarifier's effluent (which supplies its solubles
    only), a producer that is not a SpeciesReader is refused naming every
    particulate the clarifier settles."""
    plant = Plant("undeclared", time_unit="d")
    plant.add_unit(PrimaryClarifier(name="primary", model=asm1, volume=900.0))
    plant.add_unit(_Reader(asm1))
    plant.add_influent("feed", _feed(asm1), to="primary")
    plant.connect("primary.effluent", "reader.measured")
    parts = sorted(PrimaryClarifier.settling_species)
    with pytest.raises(WiringError, match=re.escape(f"reads {parts} from 'primary.effluent'")):
        plant.initial_state()


class _Swap:
    """A translator onto the same two-species model that swaps A and B."""

    def __init__(self, model):
        self.source_model = self.target_model = model

    def translate(self, C_source, digester_pH=None):
        return C_source[::-1]


@pytest.mark.parametrize(("translator", "missing"), [(None, "['A']"), ("swap", "['A', 'B']")])
def test_through_a_translator_that_mixes_species_every_source_species_is_read(
    simple_model, translator, missing
):
    """A law reading ``[A]`` from a mixer reads A alone through the identity,
    and both of the source's species through a translator that mixes them
    (the plant cannot tell which source species reach A)."""
    plant = Plant("translated", time_unit="s")
    plant.add_unit(MixerUnit("mix", ["a"], simple_model))
    plant.add_unit(ExpressionController("c", model=simple_model, signal_name="u", law="[A]"))
    plant.add_influent("feed", InfluentSeries.constant(simple_model, Q=1.0, A=1.0), to="mix.a")
    plant.connect(
        "mix.out", "c.measured", translator=None if translator is None else _Swap(simple_model)
    )
    with pytest.raises(WiringError, match=re.escape(f"reads {missing} from 'mix.out'")):
        plant.initial_state()


def test_a_controller_sensing_an_influent_directly_is_refused(asm1):
    """An influent is not a unit state, so the bus has no value for it: a
    clear error naming the influent, not a KeyError from inside the solve."""
    plant = Plant("feed_forward", time_unit="d")
    plant.add_unit(CSTRUnit("tank", asm1, 1000.0, ["in"], conditions={"T": 293.15}))
    plant.add_unit(ExpressionController("c", model=asm1, signal_name="u", law="[SNH]"))
    plant.add_influent("feed", _feed(asm1), to="tank.in")
    plant.add_influent("probe", _feed(asm1), to="c.measured")
    with pytest.raises(WiringError, match="senses influent 'probe' directly"):
        plant.initial_state()


# ----- a sensor at an outlet: sensor="unit.port" ----------------------------------------


def _dosed_mbr(net, sensor):
    """A feedback dose ahead of an MBR, measuring the heterotrophs at ``sensor``:
    the membrane holds them back, so the permeate carries almost none and the
    waste carries the bulk's."""
    plant = Plant("dosed membrane", time_unit="d")
    plant.add_unit(
        DosingUnit(
            "carbon",
            Reagent.from_species(net, SS=4e5),
            setpoint=1.0,
            measured_species="XB_H",
            sensor=sensor,
            flow_max=10.0,
        )
    )
    plant.add_unit(
        MBRUnit(
            "mbr",
            net,
            volume=1000.0,
            aeration=Aeration(kla=240.0),
            waste_flow=20.0,
            particulate_species=_PARTS,
            conditions={"T": 293.15},
        )
    )
    plant.add_influent("feed", _feed(net), to="carbon.in")
    plant.connect("carbon.out", "mbr.feed")
    return plant


@pytest.mark.parametrize("port", ["permeate", "waste"])
def test_a_sensor_naming_an_outlet_reads_that_outlet(asm1, port):
    """``sensor="mbr.<port>"`` wires the controller to that outlet and the bus
    reads exactly its swept concentration; before, the dotted name was looked up
    as a unit and refused as not in the plant."""
    plant = _dosed_mbr(asm1, f"mbr.{port}")
    cid = plant.units["carbon"].controller_id()
    bus, law = _bus_and_swept_law(plant, cid, "mbr", port)
    assert bus == law
    other = {"permeate": "waste", "waste": "permeate"}[port]
    _, other_law = _bus_and_swept_law(plant, cid, "mbr", other)
    assert law != other_law  # the two outlets differ in XB_H, so the port is the one read


def test_a_bare_sensor_with_several_outlets_must_name_one(asm1):
    """A bare ``sensor="mbr"`` on a dose is ambiguous between the permeate and
    the waste: refused, naming the outlets to choose from."""
    with pytest.raises(WiringError, match=r"'mbr' has 2 source ports \['permeate', 'waste'\]"):
        _dosed_mbr(asm1, "mbr").initial_state()


def test_a_sensor_naming_a_missing_outlet_or_unit_is_refused(asm1):
    """An outlet the sensor does not have, or a unit not in the plant, is refused
    by name."""
    with pytest.raises(UnknownPortError, match=r"no source port 'effluent'.*'permeate', 'waste'"):
        _dosed_mbr(asm1, "mbr.effluent").initial_state()
    with pytest.raises(ValueError, match=r"senses unit 'tank', which is not in the plant"):
        _dosed_mbr(asm1, "tank.out").initial_state()


def test_an_aeration_loop_on_another_unit_s_outlet_reads_it(asm1):
    """A DO loop on a tank, sensing the settler downstream at its overflow,
    reads that outlet's swept DO, as the bare ``sensor="settler"`` does."""
    plant = Plant("settled", time_unit="d")
    plant.add_unit(_aerated_tank(asm1, "settler.overflow"))
    plant.add_unit(
        TakacsClarifier(
            name="settler",
            model=asm1,
            area=1500.0,
            height=4.0,
            underflow_Q=1.8e4,
            soluble_holdup=True,
        )
    )
    plant.add_influent("feed", _feed(asm1), to="tank.in")
    plant.connect("tank.out", "settler")
    bus, law = _bus_and_swept_law(plant, "tank_aeration", "settler", "overflow")
    assert bus == law
    assert (bus, law) == _bus_and_swept_law(
        _settler_plant(asm1, True), "tank_aeration", "settler", "overflow"
    )
