"""The plant finds a unit's optional capabilities by its declared type
(``isinstance`` against a class or a ``runtime_checkable`` Protocol), not by
whether it happens to carry an attribute of the right name."""

from aquakin.plant import Aeration, MixerUnit


def test_an_aeration_attribute_alone_does_not_make_an_activated_sludge_reactor(
    make_cstr_plant, simple_model
):
    """A unit that is not an ``AerationUnit`` is not counted as an activated-sludge
    reactor, even with an ``aeration`` and a ``volume`` attribute of its own."""
    plant = make_cstr_plant()
    mixer = MixerUnit("mix", input_port_names=["a"], model=simple_model)
    mixer.aeration = Aeration(kla=10.0, species="A")
    mixer.volume = 50.0
    plant.add_unit(mixer)

    assert plant.activated_sludge_reactors() == ["tank"]
    assert plant.activated_sludge_reactors(require_volume=False) == ["tank"]
