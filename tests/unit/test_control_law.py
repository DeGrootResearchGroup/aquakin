"""The expression controller: its law's value, its errors, and the cascade order.

Each value is checked against a hand calculation from the stream it reads; each
error branch by its message. The plant-level tests build plants (no solve) to
check the producer order and the build-time checks; the solves are in
``tests/integration/test_expression_controller.py``.
"""

import re
import types

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import ExpressionController, PIController, Plant
from aquakin.plant.control_law import CHANNELS, ControlLawError, compile_law, measured_law_text
from aquakin.plant.errors import WiringError
from aquakin.plant.signal_bus import order_signal_producers
from aquakin.plant.streams import Stream

ASM1_TSS = ("XS", "XI", "XB_H", "XB_A", "XP")


def _stream(model, **conc):
    C = model.concentrations(conc, base="zero")
    return {"measured": Stream(Q=jnp.zeros(()), C=C, model=model)}


def _value(ctrl, inputs=None, t=0.0, signals=None, params=None):
    model = ctrl.model
    p = model.default_parameters() if params is None and model is not None else params
    out = ctrl.signal_outputs(jnp.asarray(t), jnp.zeros(0), inputs or {}, p, signals)
    return float(out[ctrl.signal_name])


def _ctrl(law, model=None, constants=None, name="c", signal="u"):
    return ExpressionController(
        name, model=model, signal_name=signal, law=law, constants=constants or {}
    )


# --- the law's value ---------------------------------------------------------


def test_a_species_and_constants_give_the_hand_computed_value(asm1):
    ctrl = _ctrl("offset + Kp*([SNH] - sp)", asm1, {"Kp": 40.0, "sp": 1.0, "offset": 120.0})
    assert _value(ctrl, _stream(asm1, SNH=2.5)) == pytest.approx(120.0 + 40.0 * 1.5, rel=1e-14)


def test_a_species_read_twice_is_listed_once_and_read_from_its_own_slot(asm1):
    law = compile_law("[SNH] * [SNO] + [SNH]", {}, asm1, what="x")
    assert law.species == ("SNH", "SNO")
    C = jnp.zeros(asm1.n_species)
    C = C.at[asm1.species_index["SNH"]].set(2.0).at[asm1.species_index["SNO"]].set(3.0)
    assert float(law(0.0, C, {}, asm1.default_parameters())) == pytest.approx(8.0, rel=1e-14)


def test_a_division_by_a_zero_constant_is_jax_arithmetic():
    """A named constant is a float array like a literal, so ``Kp / Ti`` with
    ``Ti = 0`` gives ``inf`` as it would with a signal in it, rather than
    raising ``ZeroDivisionError`` while the law is evaluated."""
    ctrl = _ctrl("Kp / Ti", constants={"Kp": 1.0, "Ti": 0.0})
    assert _value(ctrl) == float("inf")


def test_clip_bounds_the_output(asm1):
    ctrl = _ctrl("clip(Kp*[SNH], 0, 240)", asm1, {"Kp": 40.0})
    assert _value(ctrl, _stream(asm1, SNH=3.0)) == pytest.approx(120.0, rel=1e-14)
    assert _value(ctrl, _stream(asm1, SNH=10.0)) == 240.0
    assert _value(ctrl, _stream(asm1, SNH=-1.0)) == 0.0


def test_tss_is_the_benchmark_sum_on_asm1(asm1):
    conc = {"XS": 50.0, "XI": 20.0, "XB_H": 100.0, "XB_A": 7.0, "XP": 3.0, "SS": 99.0}
    ctrl = _ctrl("TSS", asm1)
    expected = 0.75 * sum(conc[s] for s in ASM1_TSS)
    assert _value(ctrl, _stream(asm1, **conc)) == pytest.approx(expected, rel=1e-12)


def test_tn_follows_the_composition_parameter_of_the_run(asm1):
    """TN on ASM1 is SNH + SNO + SND + XND + i_XB (XB_H + XB_A) + i_XP (XP + XI);
    a changed ``i_XB`` in the parameters the plant hands the unit moves it."""
    conc = {"SNH": 2.0, "SNO": 5.0, "SND": 1.0, "XND": 3.0, "XB_H": 100.0, "XB_A": 10.0}
    conc |= {"XP": 30.0, "XI": 40.0}
    names = list(asm1.parameters)
    i_xb = next(n for n in names if n.endswith("i_XB"))
    i_xp = next(n for n in names if n.endswith("i_XP"))
    p = np.asarray(asm1.default_parameters(), float).copy()
    p[asm1.param_index[i_xb]] = 0.12
    ctrl = _ctrl("TN", asm1)

    def hand(params):
        ixb, ixp = params[asm1.param_index[i_xb]], params[asm1.param_index[i_xp]]
        return (
            conc["SNH"] + conc["SNO"] + conc["SND"] + conc["XND"]
            + ixb * (conc["XB_H"] + conc["XB_A"]) + ixp * (conc["XP"] + conc["XI"])
        )

    default = np.asarray(asm1.default_parameters(), float)
    assert _value(ctrl, _stream(asm1, **conc)) == pytest.approx(hand(default), rel=1e-10)
    moved = _value(ctrl, _stream(asm1, **conc), params=jnp.asarray(p))
    assert moved == pytest.approx(hand(p), rel=1e-10)
    assert moved != pytest.approx(hand(default), rel=1e-6)


def test_a_name_read_twice_is_one_read(asm1):
    """A channel or signal used twice is read once and counted once."""
    conc = {"XS": 40.0}
    tss = _ctrl("TSS - 0.5*TSS", asm1)
    assert tss._law.channels == ("TSS",)
    assert _value(tss, _stream(asm1, **conc)) == pytest.approx(0.5 * 0.75 * 40.0, rel=1e-14)
    sig = _ctrl("a*a + a")
    assert sig.required_signals == ("a",)
    assert _value(sig, signals={"a": 3.0}) == 12.0


def test_a_closure_language_must_say_what_a_name_is():
    from aquakin.core.time_expr import ClosureParser

    with pytest.raises(NotImplementedError, match="ClosureParser does not say what a name reads"):
        ClosureParser("x").parse()


def test_the_clock_pi_and_e():
    ctrl = _ctrl("2*t + pi - e")
    assert _value(ctrl, t=3.0) == pytest.approx(6.0 + np.pi - np.e, rel=1e-14)


def test_a_signal_is_read_from_the_bus_so_far():
    ctrl = _ctrl("0.5*kla_tank3 + 1")
    assert ctrl.required_signals == ("kla_tank3",)
    assert _value(ctrl, signals={"kla_tank3": 100.0}) == 51.0


def test_a_law_compiles_to_a_traceable_differentiable_function(asm1):
    """d/d[SNH] of clip(Kp*([SNH] - sp), 0, 240) is Kp inside the bounds, 0 outside."""
    law = compile_law("clip(Kp*([SNH] - sp), 0, 240)", {"Kp": 40.0, "sp": 1.0}, asm1, what="x")
    i = asm1.species_index["SNH"]

    def f(snh):
        C = jnp.zeros(asm1.n_species).at[i].set(snh)
        return law(0.0, C, {}, asm1.default_parameters())

    import jax

    assert float(jax.jit(jax.grad(f))(2.0)) == 40.0
    assert float(jax.grad(f)(20.0)) == 0.0


def test_the_pi_controller_ignores_the_bus(asm1):
    pi = PIController("pi", asm1, "SO", 2.0, 25.0, 0.002, 0.001, 120.0, 0.0, 360.0, "kla")
    inputs = _stream(asm1, SO=1.0)
    alone = pi.signal_outputs(0.0, pi.initial_state(), inputs, None)
    with_bus = pi.signal_outputs(0.0, pi.initial_state(), inputs, None, {"other": 5.0})
    assert float(alone["kla"]) == float(with_bus["kla"]) == 145.0


def test_the_unit_is_stateless_with_one_port_only_when_sensing(asm1):
    sensing = _ctrl("[SNH]", asm1)
    blind = _ctrl("1")
    assert (sensing.state_size, sensing.state_names(), sensing.output_ports) == (0, (), [])
    assert sensing.input_ports == ["measured"] and blind.input_ports == []
    assert sensing.compute_outputs(0.0, None, {}, None) == {}
    assert sensing.flow_outputs({}, None) == {}


# --- errors at construction ----------------------------------------------------


@pytest.mark.parametrize(
    ("law", "match"),
    [
        ("Kp*", "expected a number, a name, '\\[species\\]' or '\\('"),
        ("", "the expression is empty"),
        ("foo(1)", "'foo' at position 0 is not a function a control law can call"),
        ("clip(1, 2)", "clip\\(\\) takes 3 argument"),
        ("1 2", "expected an operator"),
    ],
)
def test_an_unreadable_law_names_the_controller(law, match):
    with pytest.raises(ControlLawError, match=f"ExpressionController 'c': {match}"):
        _ctrl(law)


@pytest.mark.parametrize("name", ["t", "pi", "e", "clip", "TSS"])
def test_a_constant_cannot_take_a_name_the_law_reserves(name):
    with pytest.raises(ControlLawError, match=f"the constant '{name}' takes a name"):
        _ctrl("1", constants={name: 1.0})


def test_a_reserved_constant_is_refused_with_the_whole_message():
    message = (
        "ExpressionController 'c': the constant 'TSS' takes a name the law already gives a "
        "meaning (the clock 't', 'pi', 'e', a function or a measurement channel); rename it"
    )
    with pytest.raises(ControlLawError, match=f"^{re.escape(message)}$"):
        _ctrl("1", constants={"TSS": 1.0})


def test_a_species_not_in_the_model_gets_a_hint(asm1):
    with pytest.raises(ControlLawError, match=r"'\[SNHH\]' at position 0 is not a species.*SNH"):
        _ctrl("[SNHH]", asm1)


def test_a_law_error_keeps_its_position_under_the_controller_s_name(asm1):
    """The controller's name is added to the message without losing where the
    error is, which the editor marks (#1344)."""
    with pytest.raises(ControlLawError, match=r"^ExpressionController 'c': ") as info:
        _ctrl("2 * [SNHH]", asm1)
    assert info.value.position == 4


@pytest.mark.parametrize("law", ["[SNH] + 1", "2*TSS"])
def test_a_law_reading_the_stream_needs_a_model(law):
    with pytest.raises(ControlLawError, match=r"senses no stream\. Give it model="):
        _ctrl(law)


def test_a_channel_the_model_cannot_give_is_refused(simple_model):
    with pytest.raises(ControlLawError, match="has no TSS species"):
        _ctrl("TSS", simple_model)


def test_the_published_signal_cannot_be_a_channel_name():
    with pytest.raises(ControlLawError, match="signal_name 'TN' is the name of a measurement"):
        _ctrl("1", signal="TN")


def test_channels_exclude_flow_and_temperature():
    assert set(CHANNELS) == {"TSS", "COD", "TN", "TKN", "NOx", "TP"}


# --- errors when evaluated ------------------------------------------------------


def test_an_unconnected_measured_port_is_a_wiring_error(asm1):
    with pytest.raises(WiringError, match="nothing is connected to its 'measured' port"):
        _value(_ctrl("[SNH]", asm1, name="loop"))


def test_a_sensed_stream_in_another_species_order_is_refused(asm1):
    asm3 = aquakin.load_model("asm3")
    bad = {"measured": Stream(Q=jnp.zeros(()), C=asm3.default_concentrations(), model=asm3)}
    with pytest.raises(ValueError, match="would read the wrong species"):
        _value(_ctrl("[SNH]", asm1), bad)


# --- the names a law reads, checked against the plant ---------------------------


@pytest.mark.parametrize(
    ("law", "constants", "published", "match"),
    [
        ("Kpp*2", {"Kp": 1.0}, {}, "reads 'Kpp', which is not one of its constants.*Did you mean: Kp"),
        ("kla_tank*2", {}, {"kla_tank3": "a"}, "Did you mean: kla_tank3"),
        ("TSS", {}, {"TSS": "pi"}, "'TSS' is both a measurement channel of its law and a signal"),
        ("Kp", {"Kp": 1.0}, {"Kp": "pi"}, "'Kp' is both a constant of its law and a signal 'pi'"),
    ],
)
def test_check_signals_names_what_the_law_cannot_read(asm1, law, constants, published, match):
    with pytest.raises(ControlLawError, match=match):
        _ctrl(law, asm1, constants).check_signals(published)


def test_check_signals_accepts_a_published_signal():
    _ctrl("2*kla").check_signals({"kla": "pi"})  # the property: no error


def test_a_plant_build_reports_an_unknown_name_with_its_hint():
    plant = Plant("p", time_unit="d")
    plant.add_unit(_ctrl("2*speed", name="a", signal="sped"))
    with pytest.raises(ControlLawError, match=r"reads 'speed'.*Did you mean: sped"):
        plant.signals_at(0.0, jnp.zeros(0))


# --- the cascade order -----------------------------------------------------------


def test_a_consumer_listed_first_sees_its_producers_value():
    plant = Plant("cascade", time_unit="d")
    plant.add_unit(_ctrl("demand + 1", name="follow", signal="kla"))
    plant.add_unit(_ctrl("10*t", name="lead", signal="demand"))
    signals = plant.signals_at(2.0, jnp.zeros(0))
    assert float(signals["demand"]) == 20.0
    assert float(signals["kla"]) == 21.0
    assert plant._signal_order == ("lead", "follow")


def test_the_order_keeps_the_unit_order_where_the_reads_allow():
    units = {
        "a": _ctrl("c + 1", name="a", signal="a_out"),
        "b": _ctrl("1", name="b", signal="b_out"),
        "c": _ctrl("1", name="c", signal="c"),
    }
    assert order_signal_producers(units, ["a", "b", "c"]) == ("b", "c", "a")


def test_a_cycle_raises_naming_it():
    plant = Plant("loop", time_unit="d")
    plant.add_unit(_ctrl("y + 1", name="first", signal="x"))
    plant.add_unit(_ctrl("x + 1", name="second", signal="y"))
    with pytest.raises(
        ValueError,
        match="in a cycle: first -> second -> first \\('first' reads 'y' from 'second', "
        "'second' reads 'x' from 'first'\\)",
    ):
        plant.signals_at(0.0, jnp.zeros(0))


def test_a_law_reading_its_own_signal_is_a_cycle():
    with pytest.raises(ValueError, match="in a cycle: self -> self"):
        order_signal_producers({"self": _ctrl("u + 1", name="self", signal="u")}, ["self"])


# --- the units that read a signal they are told the name of ----------------------


def test_an_aeration_kla_signal_sets_the_kla_times_gain(asm1):
    """The clean-water kLa is signal * gain on oxygen and ratio * that on a
    co-stripped gas; the process-water kLa is that times ``alpha``."""
    from aquakin.plant import Aeration, CSTRUnit

    aer = Aeration(kla_signal="kla3", gain=0.5, alpha=0.4, stripped={"SNO": 0.8})
    tank = CSTRUnit("tank3", asm1, 1000.0, ["in"], aeration=aer, conditions={"T": 293.15})
    assert tank.required_signals == ("kla3",)
    kla = np.asarray(tank.kla_vector({"kla3": 100.0}))
    assert kla[asm1.species_index["SO"]] == 50.0
    assert kla[asm1.species_index["SNO"]] == pytest.approx(40.0, rel=1e-14)
    assert np.count_nonzero(kla) == 2
    process = np.asarray(tank.kla_vector({"kla3": 100.0}, process_water=True))
    np.testing.assert_allclose(process, 0.4 * kla, rtol=1e-15)


def test_an_ifas_unit_reads_its_kla_signal(asm1):
    from aquakin.plant.catalog import build_unit

    settings = {
        "model": "asm1",
        "volume": 1000.0,
        "conditions": {"T": 293.15},
        "specific_surface_area": 500.0,
        "fill_fraction": 0.5,
        "biofilm_thickness": 1e-4,
        "aeration": {"kla_signal": "kla_ifas"},
    }
    ifas = build_unit("ifas", "ifas", settings)
    assert ifas.required_signals == ("kla_ifas",)
    assert float(ifas.kla_vector({"kla_ifas": 90.0})[asm1.species_index["SO"]]) == 90.0


def test_an_ifas_unit_applies_alpha_to_its_kla_signal(asm1):
    """The IFAS bulk shares the CSTR aeration term: its oxygen transfer is
    ``alpha * signal * (do_sat - SO)``."""
    from aquakin.plant.catalog import build_unit

    settings = {
        "model": "asm1",
        "volume": 1000.0,
        "conditions": {"T": 293.15},
        "specific_surface_area": 500.0,
        "fill_fraction": 0.5,
        "biofilm_thickness": 1e-4,
        "aeration": {"kla_signal": "kla_ifas", "alpha": 0.5},
    }
    ifas = build_unit("ifas", "ifas", settings)
    C = asm1.default_concentrations()
    inputs = {"in": Stream(Q=jnp.asarray(100.0), C=C, model=asm1)}
    state = ifas.initial_state()
    oxygen, _stripped = ifas.oxygen_transfer(
        0.0, state, inputs, asm1.default_parameters(), {"kla_ifas": 90.0}
    )
    so = asm1.species_index["SO"]
    assert float(oxygen[so]) == pytest.approx(0.5 * 90.0 * (8.0 - float(state[so])), rel=1e-12)


@pytest.mark.parametrize(
    ("modes", "match"),
    [
        ({}, "exactly one of kla= \\(open loop\\), do_setpoint=.*none was given"),
        ({"kla": 1.0, "kla_signal": "k"}, "got kla and kla_signal"),
        ({"do_setpoint": 2.0, "kla_signal": "k"}, "got do_setpoint and kla_signal"),
    ],
)
def test_an_aeration_needs_exactly_one_mode(modes, match):
    from aquakin.plant import Aeration

    with pytest.raises(ValueError, match=match):
        Aeration(**modes)


@pytest.mark.parametrize(
    ("modes", "match"),
    [
        ({}, "exactly one of flow= \\(fixed\\).*none was given"),
        ({"flow": 1.0, "flow_signal": "q"}, "got flow and flow_signal"),
        ({"setpoint": 1.0, "flow_signal": "q"}, "got setpoint and flow_signal"),
    ],
)
def test_a_dosing_unit_needs_exactly_one_mode(asm1, modes, match):
    from aquakin.plant import DosingUnit, Reagent

    with pytest.raises(ValueError, match=match):
        DosingUnit("d", Reagent.from_species(asm1, SS=4e5), **modes)


def test_a_signal_driven_dose_reads_its_signal(asm1):
    from aquakin.plant import DosingUnit, Reagent

    dose = DosingUnit("d", Reagent.from_species(asm1, SS=4e5), flow_signal="q", gain=0.5)
    assert dose.required_signals == ("q",)
    feed = Stream(Q=jnp.asarray(98.0), C=asm1.concentrations({"SS": 10.0}, base="zero"), model=asm1)
    out = dose.compute_outputs(0.0, jnp.zeros(0), {"in": feed}, None, {"q": 4.0})["out"]
    assert float(out.Q) == 100.0
    assert float(out.C[asm1.species_index["SS"]]) == pytest.approx(
        (98.0 * 10.0 + 2.0 * 4e5) / 100.0, rel=1e-12
    )
    with pytest.raises(ValueError, match="reads its dose flow from a signal but no"):
        dose.compute_outputs(0.0, jnp.zeros(0), {"in": feed}, None)


@pytest.mark.parametrize(
    ("settings", "inputs"),
    [
        ({"model": "asm1", "signal_name": "u", "law": "[SNH]"}, ["measured"]),
        ({"signal_name": "u", "law": "2*t"}, []),
    ],
)
def test_the_catalogue_gives_the_measured_port_only_with_a_model(settings, inputs):
    from aquakin.plant.catalog import check_unit, unit_kind

    built = check_unit("expression_controller", "c", settings)
    assert built["ok"] and built["inputs"] == inputs
    assert unit_kind("expression_controller").ports_for(settings) == (inputs, [])


def test_a_law_s_value_is_a_float_and_it_keeps_its_text():
    law = compile_law("2", {}, what="tank4")
    value = law(0.0, None, {}, None)
    assert value.dtype == jnp.float64
    assert float(value) == 2.0
    assert law.text == "2"
    # The clock and a signal are read as given; the law's value is still a float.
    for text, t, signals, expected in [("t", 2, {}, 2.0), ("s", 0.0, {"s": 3}, 3.0)]:
        value = compile_law(text, {}, what="tank4")(t, None, signals, None)
        assert value.dtype == jnp.float64
        assert float(value) == expected
    # A named constant given as an integer is converted where every constant is.
    for constants in ({"k": 3}, {"k": "3"}):
        value = compile_law("k", constants, what="tank4")(0.0, None, {}, None)
        assert value.dtype == jnp.float64
        assert float(value) == 3.0


@pytest.mark.parametrize(
    ("text", "model", "message"),
    [
        ("COD + TN", None, "tank4: the law reads COD, TN, but the controller senses no stream."),
        ("[SNH] + COD", None, "tank4: the law reads [SNH], COD, but the controller senses no stream."),
        ("TSS", "simple_model", "tank4: model 'simple_decay' has no TSS species: no particulate of it carries COD"),
    ],
)
def test_a_law_reading_what_its_controller_cannot_sense_names_both(text, model, message, request):
    sensed = request.getfixturevalue(model) if model else None
    with pytest.raises(ControlLawError, match=re.escape(message)):
        compile_law(text, {}, sensed, what="tank4")


def test_the_law_reads_the_constants_it_is_given_and_otherwise_its_own():
    """A controller's constants are plant parameters, so the law takes their
    values at each evaluation; with none given it uses those it was compiled
    with."""
    law = compile_law("Kp*(sp - x) + c0", {"Kp": 2.0, "sp": 1.0, "c0": 0.5}, what="t")
    signals = {"x": 0.25}
    assert float(law(0.0, None, signals, None)) == pytest.approx(2.0, rel=1e-14)
    live = {"Kp": 4.0, "sp": 1.5, "c0": -0.5}
    assert float(law(0.0, None, signals, None, live)) == pytest.approx(4.5, rel=1e-14)


# --- the species a law reads ------------------------------------------------


def test_a_law_reads_its_bracketed_species_and_every_species_its_channels_weigh(asm1):
    """``[SO] + TSS`` reads SO and the particulates TSS counts. ``TKN`` reads
    the reduced nitrogen: SNH, SND and XND directly, and the biomass and inert
    particulates through their nitrogen fractions (i_XB, i_XP), which are
    composition parameters, so the species they weigh are read whatever their
    values. Expected sets written from the ASM1 definitions of TSS and TKN."""
    tss = compile_law("[SO] + TSS", {}, asm1, what="x")
    assert tss.species_read(asm1.species) == {"SO", "XI", "XS", "XB_H", "XB_A", "XP"}
    tkn = compile_law("TKN", {}, asm1, what="x")
    assert tkn.species_read(asm1.species) == {"SNH", "SND", "XND", "XB_H", "XB_A", "XI", "XP"}


def test_species_read_refuses_species_of_another_length(asm1):
    """The species name the weights' rows; a list of another length (another
    model's) is refused rather than paired with the wrong rows."""
    tss = compile_law("TSS", {}, asm1, what="x")
    with pytest.raises(ValueError, match="zip"):
        tss.species_read(asm1.species[:-1])


def test_a_controller_declares_what_it_reads(asm1):
    """A PI controller reads its measured species; an expression controller
    what its law reads; one sensing nothing reads nothing."""
    pi = PIController("pi", asm1, "SNH", 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 10.0, "u")
    assert pi.species_read("measured") == {"SNH"}
    assert _ctrl("[SNO] * 2", asm1).species_read("measured") == {"SNO"}
    assert _ctrl("3.0").species_read("measured") == frozenset()


def test_measured_law_text_writes_a_species_in_brackets_and_a_channel_bare(asm1):
    """What a sensor or controller measures becomes ``[species]`` or the
    channel's name; a name that is neither gives ``None`` for the caller to
    report; one that is both is refused."""
    assert measured_law_text("SNO", asm1, "x") == "[SNO]"
    assert measured_law_text("NOx", asm1, "x") == "NOx"
    assert measured_law_text("SNO3", asm1, "x") is None
    both = types.SimpleNamespace(species_index={"TKN": 0}, species=["TKN"], name="m")
    with pytest.raises(ValueError, match="pi: 'TKN' is both a species of model 'm' and a measurement channel"):
        measured_law_text("TKN", both, "pi")


def _pi_measures(pi, model, C, kinetic=None):
    """What ``pi`` measures in a stream of ``C``: with ``Kp = 1`` and the
    setpoint, offset and integral at 0, its unclipped output is minus it."""
    kinetic = model.default_parameters() if kinetic is None else kinetic
    params = jnp.concatenate([jnp.asarray(kinetic), jnp.asarray(pi.flow_param_defaults())])
    stream = Stream(Q=jnp.asarray(1.0), C=jnp.asarray(C), model=model)
    out = pi.signal_outputs(0.0, jnp.zeros(1), {"measured": stream}, params)
    return -float(out["u"])


def test_a_pi_controller_reads_a_channel_as_the_sum_it_weighs(asm3_2step_n2o_nhx):
    """``NOx`` is nitrite plus nitrate: the controller reads 2 + 3, declares
    both species, and no other species moves the reading."""
    m = asm3_2step_n2o_nhx
    pi = PIController("pi", m, "NOx", 0.0, 1.0, 1.0, 1.0, 0.0, -1e9, 1e9, "u")
    C = np.full(len(m.species), 7.0)
    C[m.species_index["SNO2"]], C[m.species_index["SNO3"]] = 2.0, 3.0
    others = np.zeros(len(m.species))
    others[m.species_index["SNO2"]], others[m.species_index["SNO3"]] = 2.0, 3.0
    assert _pi_measures(pi, m, C) == 5.0
    assert _pi_measures(pi, m, others) == 5.0
    assert pi.species_read("measured") == {"SNO2", "SNO3"}
    on_signal = PIController("pi", None, None, 0.0, 1.0, 1.0, 1.0, 0.0, -1e9, 1e9, "u", measured_signal="m")
    assert on_signal.species_read("measured") == frozenset()


def test_a_pi_controller_channel_follows_the_composition_parameters(asm1):
    """ASM1's TKN weighs the biomass by ``i_XB``: raising it by 0.01 raises the
    reading by 0.01 of the biomass, so the controller reads its parameters."""
    pi = PIController("pi", asm1, "TKN", 0.0, 1.0, 1.0, 1.0, 0.0, -1e9, 1e9, "u")
    C = np.zeros(len(asm1.species))
    C[asm1.species_index["XB_H"]], C[asm1.species_index["XB_A"]] = 1000.0, 100.0
    C[asm1.species_index["SNH"]] = 4.0
    theta = np.array(asm1.default_parameters(), dtype=float)
    base = _pi_measures(pi, asm1, C, theta)
    assert base == pytest.approx(4.0 + theta[asm1.param_index["i_XB"]] * 1100.0, rel=1e-12)
    theta[asm1.param_index["i_XB"]] += 0.01
    assert _pi_measures(pi, asm1, C, theta) - base == pytest.approx(11.0, rel=1e-9)


def test_a_pi_controller_refuses_a_name_neither_species_nor_channel(asm1):
    with pytest.raises(ValueError, match=r"measured species 'NOX' not in model 'asm1', and not a measurement "
                                         r"channel \(.*NOx.*\)\. Did you mean: SNO, NOx\?"):
        PIController("pi", asm1, "NOX", 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 10.0, "u")


@pytest.mark.parametrize(
    "text, signals",
    [("t/t", {}), ("s/s", {"s": 0.0}), ("s/s", {"s": 0})],
    ids=["clock", "float signal", "int signal"],
)
def test_the_clock_and_a_signal_are_read_as_float_arrays(text, signals):
    """The law's ``t`` and signal leaves returned the raw Python number, so
    ``t/t`` at ``t = 0`` ran as Python arithmetic and raised
    ``ZeroDivisionError``; the time language's ``t`` gives ``nan`` (#1423)."""
    law = compile_law(text, {}, what="x")
    assert np.isnan(float(law(0.0, None, signals, None)))
    assert float(law(2.0, None, dict.fromkeys(signals, 2.0), None)) == 1.0



def test_a_species_read_from_integer_concentrations_is_a_float_array(asm1):
    """A bracketed species goes through the same float leaf as the clock and the
    signals, so the law's value is a float array whatever the caller passes."""
    law = compile_law("[SNH]", {}, asm1, what="x")
    C = np.zeros(len(asm1.species), dtype=int)
    C[asm1.species_index["SNH"]] = 3
    value = law(0.0, C, {}, None)
    assert float(value) == 3.0
    assert jnp.asarray(value).dtype == jnp.float64


# --- where a law's step() switches (#1640) -------------------------------------


def test_a_law_s_steps_of_the_clock_switch_where_they_cross_zero():
    """Each ``step`` of the clock alone, affine in ``t``, switches at
    ``-b / a``, whatever the slope's sign: the times a solve lands on."""
    law = compile_law("step(t - 300) - step(2*t - 604) + step(10 - t)", {}, what="c")
    np.testing.assert_allclose(np.asarray(law.switch_times()), [300.0, 302.0, 10.0], rtol=1e-12)


def test_a_law_s_switch_follows_the_constants_it_is_given():
    """A switch a constant sets is at the compiled value, or at the value the
    controller passes; through the controller, its parameter's value."""
    law = compile_law("A*step(t - t_on)", {"A": 2.0, "t_on": 5.0}, what="c")
    np.testing.assert_allclose(np.asarray(law.switch_times()), [5.0], rtol=1e-12)
    np.testing.assert_allclose(
        np.asarray(law.switch_times({"A": 2.0, "t_on": 7.5})), [7.5], rtol=1e-12
    )
    ctrl = _ctrl("step(t - t_on)", constants={"t_on": 5.0})
    plant = Plant("p", time_unit="d")
    plant.add_unit(ctrl)
    params = plant.default_parameters().at[plant.parameter_index("c.t_on")].set(9.0)
    np.testing.assert_allclose(
        np.asarray(ctrl.setpoint_switch_times(plant._params_for_unit("c", params))),
        [9.0],
        rtol=1e-12,
    )


def test_a_law_s_repeating_switches_follow_the_constants_it_is_given():
    """Rows of a time and a period, at the compiled values or those passed; the
    controller passes its parameters' and says which law has one not found."""
    text = "step(on - mod(t, P))"
    law = compile_law(text, {"on": 0.25, "P": 2.0}, what="c")
    np.testing.assert_allclose(np.asarray(law.repeating_switches()), [[0, 2], [0.25, 2]])
    moved = np.asarray(law.repeating_switches({"on": 0.5, "P": 3.0}))
    np.testing.assert_allclose(moved, [[0, 3], [0.5, 3]])
    assert law.unlocated_switches == 0

    ctrl = _ctrl(text, constants={"on": 0.25, "P": 2.0})
    assert ctrl.unlocated_switches() == []
    hidden = _ctrl("2*step(sin(t))")
    assert hidden.unlocated_switches() == ["2*step(sin(t))"]


@pytest.mark.parametrize(
    "law",
    [
        "step([SNH] - 1)",
        "step(t - [SNH])",
        "step(TN - 1)",
        "step(u - t)",
        "step(sin(t))",
        "step(3 - 1)",
        "step(t*(t - 1)*(t - 2) + t - 3)",
    ],
)
def test_a_step_of_the_state_or_not_a_line_in_t_is_not_located(asm1, law):
    """A ``step`` of a species, a channel or a signal switches where the
    solution puts it, and one not on a line in ``t`` where no line does: none
    is given a time."""
    assert compile_law(law, {}, asm1, what="c").switch_times().shape == (0,)


def test_a_step_of_the_clock_inside_one_of_the_state_is_located(asm1):
    """In ``step(step(t - 4) * [SNH])`` the inner step reads only the clock,
    so it is located, and the outer one, which reads the state, is not."""
    law = compile_law("step(step(t - 4) * [SNH] - 1) + step(t - 7)", {}, asm1, what="c")
    np.testing.assert_allclose(np.asarray(law.switch_times()), [4.0, 7.0], rtol=1e-12)


def test_a_law_with_no_step_has_no_switch():
    assert compile_law("2*t + 1", {}, what="c").switch_times().shape == (0,)


@pytest.mark.parametrize(
    "law", ["[SNH] + step([SNH] - 1)", "TN + step(TN - 1)", "u + step(u - 1)"]
)
def test_a_step_of_a_name_read_before_it_is_still_of_the_state(asm1, law):
    """A ``step`` of a species, channel or signal already read earlier in the
    law is still a step of the state: no time is located (and none is read
    from a stream the law has not been given)."""
    assert compile_law(law, {}, asm1, what="c").switch_times().shape == (0,)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("gain*step(t - tc)", {"tc"}),
        # A level the measurement crosses sets when the law switches too.
        ("gain*step([A] - level) + tc", {"level"}),
        ("gain*tc + level", set()),
    ],
)
def test_a_law_knows_the_constants_its_steps_read(simple_model, text, expected):
    """The constants a ``step`` argument reads, whatever else it reads: those a
    derivative of a solve is refused by."""
    law = compile_law(text, {"gain": 2.0, "level": 0.4, "tc": 2.0}, simple_model, what="law")
    assert law.step_constants == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("gain*mod(t, P)", {"P"}),
        ("gain*sin(2*pi*mod(t, P)/P)", set()),
        # The jump shows only times something else the law reads.
        ("[A]*mod(t, P)", {"P"}),
        ("TSS*mod(t, P)", {"P"}),
        ("other*mod(t, P)", {"P"}),
        ("floor([A]/level)*gain + gain*sin(2*pi*mod(t, P)/P)", {"level"}),
    ],
)
def test_a_law_knows_the_constants_that_set_where_it_jumps(asm1, text, expected):
    law = compile_law(text.replace("[A]", "[SNH]"), {"gain": 2.0, "level": 0.4, "P": 3.0}, asm1,
                      what="law")
    assert law.jump_constants == law.switch_constants == expected
