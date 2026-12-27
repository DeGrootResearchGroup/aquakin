"""The plant finds a unit's optional capabilities by its declared type
(``isinstance`` against a class or a ``runtime_checkable`` Protocol), not by
whether it happens to carry an attribute of the right name."""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import (
    Aeration,
    DosingUnit,
    MixerUnit,
    Plant,
    Reagent,
    StorageTank,
)
from aquakin.plant.cstr import AerationUnit
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.results import PlantSolution
from aquakin.plant.units import FixedVolumeUnit, unit_as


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


def test_an_aerated_unit_without_a_volume_needs_require_volume_false(
    make_cstr_plant, simple_model
):
    """An ``AerationUnit`` with no fixed ``volume`` (an aerated mixing chamber,
    say) is counted only when the volume is not required, and the heat balance
    does not track its temperature."""

    class AeratedMixer(MixerUnit, AerationUnit):
        """A stateless aerated unit: an ``AerationUnit`` with no ``volume``."""

    plant = make_cstr_plant()
    chamber = AeratedMixer("chamber", input_port_names=["a"], model=simple_model)
    chamber.aeration = Aeration(kla=10.0, species="A")
    plant.add_unit(chamber)

    assert not isinstance(chamber, FixedVolumeUnit)
    assert isinstance(plant.units["tank"], FixedVolumeUnit)
    assert plant.activated_sludge_reactors() == ["tank"]
    assert plant.activated_sludge_reactors(require_volume=False) == ["tank", "chamber"]
    assert aquakin.HeatBalanceTemperature().tracked_units(plant) == ["tank"]


def test_unit_as_returns_the_unit_or_names_the_one_lacking_the_capability(
    make_cstr_plant, simple_model
):
    """``unit_as`` hands back a unit that has the capability and raises a
    ``TypeError`` naming the unit (and its class) for one that does not."""
    plant = make_cstr_plant()
    plant.add_unit(MixerUnit("mix", input_port_names=["a"], model=simple_model))

    assert unit_as(plant.units, "tank", FixedVolumeUnit) is plant.units["tank"]
    with pytest.raises(TypeError, match=r"unit 'mix' \(MixerUnit\) is not a FixedVolumeUnit"):
        unit_as(plant.units, "mix", FixedVolumeUnit)


def test_a_temperature_model_tracking_a_unit_without_a_volume_is_named(
    make_cstr_plant, simple_model
):
    """A custom temperature model whose ``tracked_units`` lists a unit with no
    fixed volume fails when the plant lays out its state, naming the unit,
    rather than with an ``AttributeError`` on ``volume``."""

    class TracksTheMixer(aquakin.HeatBalanceTemperature):
        """Tracks every unit, volumed or not."""

        def tracked_units(self, plant):
            return list(plant.units)

    plant = make_cstr_plant()
    plant.add_unit(MixerUnit("mix", input_port_names=["a"], model=simple_model))
    plant.set_temperature_model(TracksTheMixer())
    with pytest.raises(TypeError, match=r"unit 'mix' .* not a FixedVolumeUnit"):
        plant.initial_state()


def test_only_a_flow_parameterized_unit_gets_plant_parameters(make_cstr_plant, simple_model):
    """The plant gives operating parameters to a ``FlowParameterized`` unit
    only: a unit with a ``flow_param_defaults`` method of its own (no mixin)
    adds no ``"<unit>.<setting>"`` parameter."""

    class LooksParameterized(MixerUnit):
        """Carries the hooks without inheriting ``FlowParameterized``."""

        def flow_param_defaults(self):
            return [1.0]

        def flow_param_local_names(self):
            return ["q"]

    plant = make_cstr_plant()
    plant.add_unit(LooksParameterized("mix", input_port_names=["a"], model=simple_model))
    assert not any(n.startswith("mix.") for n in plant.parameter_names())


def test_the_mass_balance_counts_a_dosed_reagent_as_inflow():
    """A ``ReagentDosingUnit``'s reagent enters the COD balance as inflow:
    ``Q_feed C_feed + Q_dose C_reagent`` over the window, once (the mixer after
    it adds none), and the stateless plant closes."""
    asm1 = aquakin.load_model("asm1")
    plant = Plant("dose", time_unit="d")
    plant.add_unit(DosingUnit("carbon", Reagent.from_species(asm1, SS=4e5), flow=2.0))
    plant.add_unit(MixerUnit("mix", input_port_names=["a"], model=asm1))  # no reagent
    plant.add_influent(
        "feed", InfluentSeries.constant(asm1, SS=60.0, Q=1000.0), to="carbon.in"
    )
    plant.connect("carbon.out", "mix.a")
    # Stateless, so the solution is its time axis and an empty state.
    sol = PlantSolution(t=jnp.array([0.0, 0.5, 1.0]), state=jnp.zeros((3, 0)), plant=plant, params=plant.default_parameters())

    cod = plant.mass_balance(sol, components=("COD",)).components["COD"]

    assert cod.inflow == pytest.approx((1000.0 * 60.0 + 2.0 * 4e5) * 1.0, rel=1e-12)
    assert cod.imbalance == pytest.approx(0.0, abs=1e-9 * cod.inflow)


def test_a_unit_that_is_not_coupling_aware_gets_its_block_from_the_wiring(simple_model):
    """A ``CouplingAware`` unit declares its own block of the structural Jacobian
    pattern. Another stateful unit (a storage tank) has its rows from the plant's
    wiring: each concentration reads itself, the volume and the same species in
    the tank that feeds it. Left to a probe, they were lost while no flow ran."""
    plant = Plant("p", time_unit="s")
    plant.add_unit(aquakin.plant.CSTRUnit(
        name="tank", model=simple_model, volume=100.0, input_port_names=["inlet"],
        conditions={"T": 293.15}))
    plant.add_unit(StorageTank("store", simple_model, volume=50.0, output_flow=10.0))
    plant.add_influent("feed", InfluentSeries.constant(simple_model, A=1.0, Q=10.0),
                       to="tank.inlet")
    plant.connect("tank.out", "store.in")
    plant._build_state_layout()

    P = plant._colored._structural_plant_pattern()

    t_off, t_size = plant._state_layout["tank"]
    s_off, s_size = plant._state_layout["store"]
    tank_self = np.asarray(plant.units["tank"].coupling_pattern().self_pattern, dtype=bool)
    np.testing.assert_array_equal(P[t_off:t_off + t_size, t_off:t_off + t_size], tank_self)
    n = simple_model.n_species
    own, fed = P[s_off:s_off + s_size, s_off:s_off + s_size], P[s_off:s_off + s_size, t_off:t_off + t_size]
    np.testing.assert_array_equal(own[:n, :n], np.eye(n, dtype=bool))
    assert own[:, n].all()
    np.testing.assert_array_equal(fed[:n], np.eye(n, dtype=bool))
    assert not fed[n].any()
