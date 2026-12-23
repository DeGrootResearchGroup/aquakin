"""Every catalogue unit declares its state layout (#1627 step 1).

A unit's ``state_layout()`` names each state entry's phase, unit, compartment
and carried species, and ``compartment_volumes`` the volume each compartment
holds. These tests check the declarations of the shipped units against their
settings and against inventories worked out by hand, independent of the
mass balance that will read them.
"""

from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.core.phases import PHASES
from aquakin.plant.catalog import build_unit
from aquakin.plant.plant import Plant
from aquakin.plant.state_layout import STATE_PHASES, layout_inventory
from aquakin.plant.steady_solve import _clamped_states
from aquakin.plant.units import StatelessUnit, Unit, unit_model
from tests.catalog_cases import BUILDABLE

#: Catalogue kinds plus the variants whose layouts differ: a lumped settler with
#: a soluble holdup, a growing biofilm, a filtered primary clarifier, an SBR with
#: a holding volume, a sensor of a signal.
VARIANTS = {
    "clarifier_lumped": (
        "clarifier",
        {**BUILDABLE["clarifier"], "composition_mode": "lumped_tss", "soluble_holdup": True},
    ),
    "ifas_growing": (
        "ifas",
        {**BUILDABLE["ifas"], "dynamic_thickness": True, "biofilm_density": 1e4},
    ),
    "primary_filtered": ("primary_clarifier", {**BUILDABLE["primary_clarifier"], "t_m": 0.1, "initial_flow": 2000.0}),
    "sbr_storage": (
        "sbr",
        {**BUILDABLE["sbr"], "feed": "storage", "storage_volume": 50.0},
    ),
}
CASES = {k: (k, v) for k, v in BUILDABLE.items()} | VARIANTS


def _build(name, catalogue_models):
    kind, settings = CASES[name]
    return build_unit(kind, "u", settings, models=catalogue_models)


def _unit_params(unit):
    """The unit's parameter vector in a one-unit plant (its sizes and
    settings), as the plant hands it to the unit."""
    p = Plant("p", time_unit="d")
    p.add_unit(unit)
    p._build_state_layout()
    p._build_parameter_layout()
    return p._params_for_unit(unit.name, p.default_parameters())


def _content(model):
    return {
        q: aquakin.canonical_content(model, q, electron_acceptor_cod=False)
        for q in ("COD", "N")
    }


#: Every case that builds a unit: an influent builds a record, and an
#: activated-sludge tank a group of CSTRs, each a case of its own.
STATEFUL_UNITS = sorted(n for n in CASES if n not in {"influent", "activated_sludge_tank"})


@pytest.mark.parametrize("name", STATEFUL_UNITS)
def test_every_entry_is_classed_and_held_somewhere(name, catalogue_models):
    """Each entry has a known phase; a non-material entry (phase ``none``)
    carries nothing; each carried species is the model's; every compartment
    named has a positive, finite volume at the unit's initial state, and no other
    volume is given."""
    unit = _build(name, catalogue_models)
    assert isinstance(unit, Unit)
    layout = unit.state_layout()
    assert layout.names == tuple(unit.state_names())
    assert layout.size == unit.state_size == np.asarray(unit.initial_state()).shape[0]
    model = unit_model(unit)
    for e in layout.entries:
        assert e.phase in STATE_PHASES, e
        if e.carries:
            assert model is not None and {s for s, _ in e.carries} <= set(model.species), e
            assert e.phase in PHASES, e
    volumes = unit.compartment_volumes(unit.initial_state(), _unit_params(unit))
    assert set(volumes) == set(layout.compartments)
    for c in layout.compartments:
        v = float(volumes[c])
        assert np.isfinite(v) and v > 0.0, (c, v)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("cstr", {"liquid": 1000.0}),
        ("mbr", {"liquid": 1000.0}),
        ("primary_clarifier", {"liquid": 900.0}),
        ("headspace_digester", {"liquid": 3400.0}),
        ("clarifier", {f"layer{k}": 1500.0 * 4.0 / 10 for k in range(1, 11)}),
        ("delay", {"transit": 0.01}),
        ("ifas", {"liquid": 1000.0, **{f"film{k}": 1000.0 * 500.0 * 0.5 * 1e-4 / 8
                                       for k in range(1, 9)}}),
    ],
)
def test_compartment_volumes_follow_the_settings(name, expected, catalogue_models):
    """The volumes come from the unit's settings: the tank volume, the settler
    area times height per layer, the carrier area times film thickness per
    layer, the delay's ``tau``."""
    unit = _build(name, catalogue_models)
    volumes = unit.compartment_volumes(unit.initial_state(), _unit_params(unit))
    for c, v in expected.items():
        assert float(volumes[c]) == pytest.approx(v, rel=1e-12)


def test_the_headspace_volume_is_the_gas_volume_setting(catalogue_models):
    unit = _build("headspace_digester", catalogue_models)
    volumes = unit.compartment_volumes(unit.initial_state(), _unit_params(unit))
    assert float(volumes["gas"]) == pytest.approx(unit.gas_volume, rel=1e-12)


@pytest.mark.parametrize("name", ["storage", "sbr", "sbr_storage"])
def test_a_variable_volume_is_read_from_the_state(name, catalogue_models):
    """A tank whose level varies holds its contents at the ``V`` state."""
    unit = _build(name, catalogue_models)
    y = np.asarray(unit.initial_state(), dtype=float).copy()
    names = list(unit.state_names())
    y[names.index("V")] = 37.0
    if "storage.V" in names:
        y[names.index("storage.V")] = 11.0
    volumes = unit.compartment_volumes(jnp.asarray(y), _unit_params(unit))
    assert float(volumes["liquid"]) == 37.0
    if "storage.V" in names:
        assert float(volumes["storage"]) == 11.0


def test_the_adm1_digester_holds_its_gas_species_in_the_headspace(adm1, catalogue_models):
    """The headspace states are phase ``gas``, held at ``V_gas`` (the model
    parameter); every other species is held in the liquid."""
    unit = _build("digester", catalogue_models)
    entries = {e.name: e for e in unit.state_layout().entries}
    gas = {s for s in adm1.species if adm1.species_phases[s] == "gas"}
    assert gas == {"S_gas_h2", "S_gas_ch4", "S_gas_co2"}
    for s in adm1.species:
        assert entries[s].compartment == ("gas" if s in gas else "liquid"), s
        assert entries[s].phase == adm1.species_phases[s]
    params = _unit_params(unit)
    volumes = unit.compartment_volumes(unit.initial_state(), params)
    assert float(volumes["liquid"]) == 3400.0
    assert float(volumes["gas"]) == float(params[adm1.param_index["V_gas"]]) == 300.0


def test_the_headspace_digester_classes_its_gas_states_as_gas(catalogue_models):
    unit = _build("headspace_digester", catalogue_models)
    model = unit.model
    gas = [e for e in unit.state_layout().entries if e.name.startswith("gas.")]
    assert gas, "the plant-wide model declares dissolved gases"
    for e in gas:
        sp = e.name.removeprefix("gas.")
        assert (e.phase, e.compartment, e.carries) == ("gas", "gas", ((sp, 1.0),))
        assert e.unit == model.units_of(sp)


def test_a_lumped_settler_layer_carries_one_gram_of_tss_per_gram(catalogue_models):
    """A ``layer<k>.TSS`` entry carries the particulate species at the default
    solids composition, scaled so the TSS it carries is the TSS it holds, and
    marks N and P as estimates with the unit's own caveats."""
    unit = _build("clarifier_lumped", catalogue_models)
    tss = [e for e in unit.state_layout().entries if e.name.endswith(".TSS")]
    assert len(tss) == unit.n_layers
    factors = dict(zip(unit.particulate_species, unit._part_tss_factors, strict=True))
    for e in tss:
        assert sum(w * factors[s] for s, w in e.carries) == pytest.approx(1.0, rel=1e-12)
        assert dict(e.approximate) == unit._inventory_caveats()
        assert set(dict(e.approximate)) == {"N", "P"}
    assert unit.state_layout().caveats() == unit._inventory_caveats()


def test_a_per_species_settler_states_no_caveat(catalogue_models):
    unit = _build("clarifier", catalogue_models)
    assert unit.composition_mode == "per_species"
    assert unit.state_layout().caveats() == {}


@pytest.mark.parametrize("name", STATEFUL_UNITS)
def test_signed_entries_are_those_the_steady_clamp_leaves_free(name, catalogue_models):
    """Only a PI controller's integral is signed among the catalogue cases (the
    catalogue sensor measures a species, so its lags are not), and the steady
    clamp frees exactly the signed entries."""
    unit = _build(name, catalogue_models)
    expected = ("integral",) if name == "pi_controller" else ()
    assert unit.state_layout().signed == expected
    plant = Plant("p", time_unit="d")
    plant.add_unit(unit)
    plant._build_state_layout()
    mask = _clamped_states(plant, unit.state_size, True)
    clamped = (True,) * unit.state_size if mask is True else mask
    free = tuple(n for n, c in zip(unit.state_layout().names, clamped, strict=True) if not c)
    assert free == expected


def test_a_sensor_of_a_signal_has_signed_lags(catalogue_models):
    sensor = build_unit(
        "sensor", "s", {"signal_name": "x", "measured_signal": "kla", "tau": 0.01, "order": 3},
        models=catalogue_models,
    )
    assert sensor.state_layout().signed == ("lag_1", "lag_2", "lag_3")


def _inventory(unit, y):
    params = _unit_params(unit)
    content = _content(unit.model)
    return layout_inventory(
        unit.state_layout(), unit.model.species, y, unit.compartment_volumes(y, params), content
    ), content


def _random_state(unit, seed=0):
    y0 = np.asarray(unit.initial_state(), dtype=float)
    rng = np.random.default_rng(seed)
    return jnp.asarray(np.abs(y0) * 10 ** rng.uniform(-1, 1, y0.shape) + 0.01)


def test_a_tank_holds_its_volume_times_its_concentrations(catalogue_models):
    unit = _build("cstr", catalogue_models)
    y = _random_state(unit)
    inv, content = _inventory(unit, y)
    for q, vec in content.items():
        assert float(inv[q]) == pytest.approx(1000.0 * float(np.dot(y, vec)), rel=1e-13)


def test_the_delay_holds_tau_times_its_loads(catalogue_models):
    """The delay's state is the load in transit per unit time, so it holds
    ``tau * L`` of each species (#1615)."""
    unit = _build("delay", catalogue_models)
    y = _random_state(unit)
    inv, content = _inventory(unit, y)
    loads = np.asarray(y)[: unit.model.n_species]
    for q, vec in content.items():
        assert float(inv[q]) == pytest.approx(0.01 * float(np.dot(loads, vec)), rel=1e-13)


def test_the_digester_holds_liquid_at_its_volume_and_gas_at_v_gas(adm1, catalogue_models):
    unit = _build("digester", catalogue_models)
    y = _random_state(unit)
    inv, content = _inventory(unit, y)
    gas = np.asarray([adm1.species_phases[s] == "gas" for s in adm1.species])
    held = np.where(gas, 300.0, 3400.0) * np.asarray(y)
    for q, vec in content.items():
        assert float(inv[q]) == pytest.approx(float(np.dot(held, vec)), rel=1e-13)


@pytest.mark.parametrize("name", ["ifas", "ifas_growing"])
def test_an_ifas_tank_holds_its_bulk_and_its_film(name, catalogue_models):
    """The bulk at the tank volume plus each layer at ``V * A_V * L_f / n``,
    ``L_f`` read from the state when the film grows."""
    unit = _build(name, catalogue_models)
    y = np.asarray(_random_state(unit))
    n, layers = unit.model.n_species, unit.n_layers
    thickness = y[-1] if unit.dynamic_thickness else 1e-4
    rows = y[: (layers + 1) * n].reshape(layers + 1, n)
    film = 1000.0 * 500.0 * 0.5 * thickness / layers
    inv, content = _inventory(unit, jnp.asarray(y))
    for q, vec in content.items():
        expected = 1000.0 * float(rows[0] @ vec) + film * float(np.sum(rows[1:] @ vec))
        assert float(inv[q]) == pytest.approx(expected, rel=1e-13)


def test_the_sbr_holds_its_tank_and_its_holding_volume(catalogue_models):
    unit = _build("sbr_storage", catalogue_models)
    y = np.asarray(_random_state(unit))
    names = list(unit.state_names())
    n = unit.model.n_species
    C, V = y[:n], y[names.index("V")]
    C_s, V_s = y[names.index("storage." + unit.model.species[0]) :][:n], y[names.index("storage.V")]
    inv, content = _inventory(unit, jnp.asarray(y))
    for q, vec in content.items():
        expected = V * float(C @ vec) + V_s * float(C_s @ vec)
        assert float(inv[q]) == pytest.approx(expected, rel=1e-13)


def test_a_settler_inventory_traces_over_saved_states(catalogue_models):
    """The mass balance maps the inventory over every saved state, so the
    volumes and the inventory must trace: a vmap gives each state's own."""
    unit = _build("clarifier_lumped", catalogue_models)
    params = _unit_params(unit)
    content = _content(unit.model)
    states = jnp.stack([_random_state(unit, seed) for seed in range(3)])

    def one(y):
        return layout_inventory(
            unit.state_layout(), unit.model.species, y, unit.compartment_volumes(y, params),
            content,
        )["COD"]

    mapped = np.asarray(jax.vmap(one)(states))
    looped = [float(one(y)) for y in states]
    np.testing.assert_allclose(mapped, looped, rtol=1e-14)


#: The units indexable by species before the layout decided it (state size equal
#: to the model's species count, or a well-mixed liquid volume).
INDEXABLE_BEFORE = {
    "cstr", "mbr", "digester", "primary_clarifier", "primary_filtered", "storage",
    "sbr", "sbr_storage",
}
#: Indexable once the layout decides it: their bulk liquid leads their state.
NEWLY_INDEXABLE = {"ifas", "ifas_growing", "headspace_digester"}


@pytest.mark.parametrize("name", STATEFUL_UNITS)
def test_a_unit_is_indexed_by_species_when_its_layout_leads_with_concentrations(
    name, catalogue_models
):
    """Every unit indexable before still is, IFAS and the headspace digester now
    are, and nothing else (the delay holds loads, the settler layers): what
    ``list_species`` takes and what it refuses."""
    unit = _build(name, catalogue_models)
    plant = Plant("p", time_unit="d")
    plant.add_unit(unit)
    if name in INDEXABLE_BEFORE | NEWLY_INDEXABLE:
        assert plant.list_species("u") == list(unit.model.species)
    else:
        with pytest.raises(KeyError, match="state is not a concentration vector"):
            plant.list_species("u")


@pytest.mark.parametrize("name", sorted(NEWLY_INDEXABLE))
def test_a_newly_indexable_unit_reads_its_bulk_liquid_by_species(name, catalogue_models):
    """``C_named`` on an IFAS tank or a headspace digester reads its bulk
    liquid: the leading species block of its state, not a film or gas entry."""
    from aquakin.plant.results import PlantSolution

    unit = _build(name, catalogue_models)
    plant = Plant("p", time_unit="d")
    plant.add_unit(unit)
    plant._build_state_layout()
    states = jnp.stack([_random_state(unit, seed) for seed in (1, 2)])
    sol = PlantSolution(t=jnp.asarray([0.0, 1.0]), state=states, plant=plant)
    for i, sp in enumerate(unit.model.species):
        np.testing.assert_array_equal(np.asarray(sol.C_named("u", sp)), np.asarray(states[:, i]))


class _NoLayout:
    """A stateless unit of the user's own that declares no state layout."""

    name = "bare"
    state_size = 0
    input_ports: ClassVar[list[str]] = []
    output_ports: ClassVar[list[str]] = []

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


def test_a_unit_that_declares_no_layout_is_refused_and_inheriting_stateless_unit_fixes_it():
    """``add_unit`` refuses a unit without ``state_layout`` /
    ``compartment_volumes``; following its advice (inherit ``StatelessUnit``
    for a unit with no state) gives a unit the plant takes, with an empty
    layout."""
    plant = Plant("p", time_unit="d")
    with pytest.raises(TypeError, match=r"unit 'bare' \(_NoLayout\) declares no state layout"):
        plant.add_unit(_NoLayout())
    assert "bare" not in plant.units

    class Fixed(StatelessUnit, _NoLayout):
        pass

    plant.add_unit(Fixed())
    assert plant.units["bare"].state_layout().size == 0
    assert plant.units["bare"].compartment_volumes(jnp.zeros(0), None) == {}


def test_a_layout_that_disagrees_with_the_state_size_is_refused():
    """A unit whose ``state_size`` is not its layout's entry count is refused
    when added, naming both numbers."""

    class Undeclared(StatelessUnit, _NoLayout):
        state_size = 2

    plant = Plant("p", time_unit="d")
    with pytest.raises(
        ValueError, match=r"unit 'bare' has state_size 2 but its state_layout\(\) declares 0 entries"
    ):
        plant.add_unit(Undeclared())
