"""What a refusal of wrong wiring says to do, and that doing it works (#2204).

Two faults reach a run only through an edit made after the connections were:
a port fed twice (or an outlet used twice), put into ``plant.connections``, and
a unit given another model behind a feed whose units aquakin scaled by itself.
Each message names the streams and the steps; each test follows them.
"""

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import (
    CSTRUnit,
    MixerUnit,
    Plant,
    RatioSplitter,
    UnitScalingTranslator,
    WiringError,
)
from tests.helpers import constant_feed

RUNS = {
    "check": lambda p: p.check(raise_on_error=True),
    "derivative": lambda p: p.derivative(p.initial_state()),
}


def _tanks(model, *names, time_unit="s"):
    plant = Plant("x", time_unit=time_unit)
    for name in names:
        plant.add_unit(CSTRUnit(name, model, 100.0, ["in"], conditions={"T": 293.15}))
    return plant


def _refusal(plant):
    """The one message every run gives."""
    said = set()
    for run in RUNS.values():
        with pytest.raises(WiringError) as error:
            run(plant)
        said.add(str(error.value))
    (message,) = said
    return message


def _outflow(plant, port):
    unit, _, name = port.partition(".")
    return float(plant.outputs_at(0.0, plant.initial_state())[unit, name].Q)


def test_two_influents_on_a_port_are_named_and_joined_in_a_mixer(simple_model):
    plant = _tanks(simple_model, "tank")
    feeds = {"f1": constant_feed(simple_model, Q=1.0), "f2": constant_feed(simple_model, Q=3.0)}
    plant.add_influent("f1", feeds["f1"], to="tank.in")
    plant.add_influent("f2", feeds["f2"])
    plant.connections.append(dataclasses.replace(plant.connections[0], from_port="f2"))
    assert _refusal(plant) == (
        "input port 'tank.in' is fed by 2 streams (influent 'f1', influent 'f2'); a port takes "
        "one stream, so take these out (an influent with plant.remove_influent, a unit's from "
        "plant.connections) and join them in a mixer that feeds the port"
    )
    plant.add_unit(MixerUnit("mix", input_port_names=["a", "b"], model=simple_model))
    for name, port in (("f1", "mix.a"), ("f2", "mix.b")):
        plant.remove_influent(name)
        plant.add_influent(name, feeds[name], to=port)
    plant.connect("mix", "tank.in")
    plant.check(raise_on_error=True)
    assert _outflow(plant, "tank.out") == pytest.approx(4.0, rel=1e-12)


def test_two_units_on_a_port_are_named_and_joined_in_a_mixer(simple_model):
    plant = _tanks(simple_model, "a", "b", "back")
    plant.add_influent("f1", constant_feed(simple_model, Q=1.0), to="a.in")
    plant.add_influent("f2", constant_feed(simple_model, Q=3.0), to="b.in")
    plant.connect("a", "back")
    plant.connections.append(dataclasses.replace(plant.connections[-1], from_unit="b"))
    assert _refusal(plant) == (
        "input port 'back.in' is fed by 2 streams (a.out, b.out); a port takes one stream, so "
        "remove these connections from plant.connections and join them in a mixer that feeds "
        "the port"
    )
    del plant.connections[-2:]
    plant.add_unit(MixerUnit("mix", input_port_names=["a", "b"], model=simple_model))
    plant.connect("a", "mix.a")
    plant.connect("b", "mix.b")
    plant.connect("mix", "back")
    plant.check(raise_on_error=True)
    assert _outflow(plant, "back.out") == pytest.approx(4.0, rel=1e-12)


def test_the_units_an_outlet_feeds_are_named_and_a_splitter_divides_it(simple_model):
    plant = _tanks(simple_model, "a", "b", "c")
    plant.add_influent("f1", constant_feed(simple_model, Q=4.0), to="a.in")
    plant.connect("a", "b")
    plant.connections.append(dataclasses.replace(plant.connections[-1], to_unit="c"))
    assert _refusal(plant) == (
        "output port 'a.out' feeds 2 units (b.in, c.in); an outlet's stream goes to one unit, "
        "so remove these connections from plant.connections and divide the stream with a splitter"
    )
    del plant.connections[-2:]
    plant.add_unit(RatioSplitter("split", simple_model, {"b": 0.25, "c": 0.75}))
    plant.connect("a", "split")
    plant.connect("split.b", "b")
    plant.connect("split.c", "c")
    plant.check(raise_on_error=True)
    assert _outflow(plant, "c.out") == pytest.approx(3.0, rel=1e-12)


def test_a_connection_made_twice_is_told_to_drop_the_repeat(simple_model):
    """A mixer would double the feed, so it is not the advice."""
    plant = _tanks(simple_model, "tank")
    plant.add_influent("f1", constant_feed(simple_model, Q=4.0), to="tank.in")
    plant.connections.append(dataclasses.replace(plant.connections[0]))
    assert _refusal(plant) == (
        "input port 'tank.in' is fed by 2 streams (influent 'f1', connected 2 times); remove "
        "the repeats from plant.connections"
    )
    del plant.connections[1:]
    plant.check(raise_on_error=True)
    assert _outflow(plant, "tank.out") == pytest.approx(4.0, rel=1e-12)


def _in_mg(model):
    """``model`` with its solids XS in mg/m³."""
    units = {**model.species_units, "XS": "mg_COD/m3"}
    return dataclasses.replace(model, name="asm1_mg", species_units=units)


def _received(plant, unit):
    """What a mixer gives out: its feed, in the unit's own units."""
    return np.asarray(plant.outputs_at(0.0, plant.initial_state())[unit, "out"].C)


def test_a_feed_scaled_by_itself_is_made_again(asm1, asm1_kg):
    """A feed in g into a unit in kg, whose unit is then given a model in mg."""
    feed = asm1.influent({"XS": 200.0}, Q=100.0)
    plant = Plant("scaled", time_unit="d")
    plant.add_unit(MixerUnit("mix", input_port_names=["a"], model=asm1_kg))
    plant.add_influent("feed", feed, to="mix")
    plant.units["mix"].model = _in_mg(asm1)
    message = _refusal(plant)
    assert message == plant.check().wiring_errors[0]
    assert message.startswith("Connection influent 'feed' -> mix.a: the translator was built for")
    assert message.endswith(
        "Make the connection again: plant.remove_influent('feed'), then "
        "plant.add_influent('feed', ..., to='mix.a')."
    )
    assert "Build the translator" not in message
    plant.remove_influent("feed")
    plant.add_influent("feed", feed, to="mix.a")
    plant.check(raise_on_error=True)
    assert _received(plant, "mix")[asm1.species_index["XS"]] == pytest.approx(2.0e5, rel=1e-12)


def test_a_stream_between_units_scaled_by_itself_is_made_again(asm1, asm1_kg):
    plant = Plant("scaled", time_unit="d")
    plant.add_unit(MixerUnit("g", input_port_names=["a"], model=asm1))
    plant.add_unit(MixerUnit("kg", input_port_names=["a"], model=asm1_kg))
    plant.add_influent("feed", asm1.influent({"XS": 200.0}, Q=100.0), to="g")
    plant.connect("g", "kg")
    plant.units["kg"].model = _in_mg(asm1)
    assert _refusal(plant).endswith(
        "Make the connection again: remove it from plant.connections, then "
        "plant.connect('g.out', 'kg.a')."
    )
    del plant.connections[-1]
    plant.connect("g.out", "kg.a")
    plant.check(raise_on_error=True)
    assert _received(plant, "kg")[asm1.species_index["XS"]] == pytest.approx(2.0e5, rel=1e-12)


def test_a_scaled_feed_into_a_model_of_other_species_needs_a_translator(asm1, asm1_kg):
    """aquakin cannot scale between other species, so the step names ``translator=``."""

    class ToSolids:
        """Everything as the target's first species."""

        def translate(self, C, digester_pH=None):
            return jnp.zeros(asm3.n_species).at[0].set(C.sum())

    from aquakin import load_model

    asm3 = load_model("asm3")
    feed = asm1.influent({"XS": 200.0}, Q=100.0, SALK=0.0, SNH=0.0)
    plant = Plant("scaled", time_unit="d")
    plant.add_unit(MixerUnit("mix", input_port_names=["a"], model=asm1_kg))
    plant.add_influent("feed", feed, to="mix")
    plant.units["mix"].model = asm3
    message = _refusal(plant)
    assert "uses model 'asm3' with a different species list" in message
    assert message.endswith("plant.add_influent('feed', ..., to='mix.a', translator=...).")
    plant.remove_influent("feed")
    plant.add_influent("feed", feed, to="mix.a", translator=ToSolids())
    plant.check(raise_on_error=True)
    assert _received(plant, "mix")[0] == pytest.approx(float(np.sum(np.asarray(feed.C)[0])))


def test_a_translator_the_user_built_is_still_to_be_built_again(asm1, asm1_kg):
    """The advice when a connection is made with one built for other models."""
    plant = Plant("built", time_unit="d")
    plant.add_unit(MixerUnit("mix", input_port_names=["a"], model=_in_mg(asm1)))
    with pytest.raises(WiringError, match="Build the translator with the models it connects"):
        plant.add_influent(
            "feed",
            asm1.influent({"XS": 200.0}, Q=100.0),
            to="mix",
            translator=UnitScalingTranslator(asm1, asm1_kg),
        )
