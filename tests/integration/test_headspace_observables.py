"""A digester's headspace gas, measured through an observable naming the unit (#1636).

The digester's outlet is its liquid effluent, which carries none of the gas
the headspace holds (``S_gas_*``), so ``plant.stream("digester")`` reads them
as 0. An observable naming the unit, ``("digester", ["S_gas_ch4"])``, reads
such a species from the unit's state instead (owner's decision), so a fit, a
Fisher information or a saved measurement sees the methane the digester
holds. A ``"unit.port"`` reads the outlet as it is.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import InfluentSeries, Plant, PlantObservable, plant_fisher_information
from aquakin.plant.digester import ADM1DigesterUnit
from aquakin.plant.saved.writer import measured_columns

T_OBS = jnp.asarray([0.5, 1.0, 2.0])
K = "adm1.k_m_ac"


@pytest.fixture(scope="module")
def digester(adm1):
    """An ADM1 digester fed 170 m³/d of sludge at the model defaults, and
    its solve over two days."""
    plant = Plant("digester", time_unit="d")
    plant.add_unit(ADM1DigesterUnit(name="digester", model=adm1, volume=3400.0,
                                    conditions={"T": 308.15}, input_port_names=["feed"]))
    feed = dict(zip(adm1.species, map(float, adm1.default_concentrations()), strict=True))
    plant.add_influent("sludge", InfluentSeries.constant(adm1, Q=170.0, **feed), to="digester.feed")
    return plant, plant.solve((0.0, 2.0), t_eval=T_OBS)


def _state(plant, sol, species):
    """The digester's state entry ``species`` over the saved times."""
    start, _ = plant._state_layout["digester"]
    return np.asarray(sol.state)[:, start + plant.units["digester"].model.species_index[species]]


def test_a_unit_name_reads_its_headspace_gas_from_the_state(digester):
    """``("digester", [...])`` reads ``S_gas_ch4`` from the digester's state
    and ``S_IN`` from its outlet; the outlet itself, by ``"digester.effluent"`` or
    ``plant.stream``, carries no gas."""
    plant, sol = digester
    params = plant.default_parameters()
    columns = measured_columns(plant, sol, [
        PlantObservable("digester", ["S_gas_ch4", "S_IN"]),
        PlantObservable("digester.effluent", ["S_gas_ch4", "S_IN"]),
    ], params)
    methane = _state(plant, sol, "S_gas_ch4")
    assert methane.min() > 0.1  # the headspace holds methane
    np.testing.assert_array_equal(columns["digester.S_gas_ch4"], methane)
    np.testing.assert_array_equal(columns["digester.S_IN"], _state(plant, sol, "S_IN"))
    np.testing.assert_array_equal(columns["digester.effluent.S_gas_ch4"], 0.0)
    np.testing.assert_array_equal(columns["digester.effluent.S_IN"], columns["digester.S_IN"])
    i = plant.units["digester"].model.species_index["S_gas_ch4"]
    np.testing.assert_array_equal(np.asarray(plant.stream(sol, "digester").C[:, i]), 0.0)


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_the_headspace_methane_s_information_is_its_state_s_sensitivity(digester, mode):
    """The Fisher information of ``k_m_ac`` from ``("digester", ["S_gas_ch4"])``
    (sigma 1) is ``Σ (d S_gas_ch4 / dk)²`` over the samples, the derivative of
    the digester's state by a central finite difference. It used to be 0:
    the outlet's methane is 0 whatever ``k_m_ac``."""
    plant, _ = digester
    params = plant.default_parameters()
    i = plant.parameter_index(K)
    k = float(params[i])
    h = 1e-4 * k

    def methane(p):
        return _state(plant, plant.solve((0.0, 2.0), t_eval=T_OBS, params=p), "S_gas_ch4")

    slope = (methane(params.at[i].set(k + h)) - methane(params.at[i].set(k - h))) / (2 * h)
    info = plant_fisher_information(
        plant, [("digester", ["S_gas_ch4"])], T_OBS, [K], sigma=1.0, mode=mode,
        t_span=(0.0, 2.0), transforms={K: "none"},
    )
    assert np.sum(slope**2) > 0.0
    # rtol 1e-6 adaptive solves differenced at a relative step of 1e-4: the
    # slope to about 1e-4, its square to twice that.
    assert info.matrix[0, 0] == pytest.approx(np.sum(slope**2), rel=1e-3)


def test_a_sensor_set_on_the_unit_s_headspace_ranks_by_its_own_information(digester):
    """Ranked together, the methane read by the unit's name and by its outlet
    port are scored apart (the ranking does not share their columns): each by
    the D criterion of its own Fisher information, which for the outlet, with
    no gas in it, is none."""
    import aquakin
    from aquakin.plant import SensorSet, plant_rank_sensor_sets

    plant, _ = digester
    kw = dict(t_span=(0.0, 2.0), transforms={K: "none"})
    sets = [[("digester.effluent", ["S_gas_ch4"])], [("digester", ["S_gas_ch4"])]]
    ranked = plant_rank_sensor_sets(
        plant, [SensorSet(obs, sigma=1.0) for obs in sets], T_OBS, [K], **kw
    )
    by_index = {c.index: c for c in ranked}
    for i, obs in enumerate(sets):
        own = plant_fisher_information(plant, obs, T_OBS, [K], sigma=1.0, **kw)
        assert by_index[i].value == pytest.approx(aquakin.design_criterion(own, "D"), rel=1e-9)
    own = plant_fisher_information(plant, sets[1], T_OBS, [K], sigma=1.0, **kw)
    assert float(own.matrix[0, 0]) > 0.0
    assert [c.index for c in ranked] == [1, 0]


def test_a_headspace_read_without_the_state_is_refused(digester):
    """A measurement that reads the unit's state, given only its streams,
    says so rather than reading the outlet's 0."""
    from aquakin.plant.saved.writer import series_columns

    plant, sol = digester
    params = plant.default_parameters()
    with pytest.raises(ValueError, match="'digester' reads species from its unit's state"):
        series_columns(plant, lambda name: plant.stream(sol, name, params),
                       [PlantObservable("digester", ["S_gas_ch4"])], params)


def test_a_stateless_unit_s_name_reads_its_outlet(asm1):
    """A unit with no state holds nothing in a headspace: its name reads its
    outlet, as its ``"unit.port"`` does."""
    from aquakin.plant import CSTRUnit, MixerUnit

    plant = Plant("mix", time_unit="d")
    plant.add_unit(CSTRUnit(name="tank", model=asm1, volume=100.0, input_port_names=["in"],
                            conditions={"T": 293.15}))
    plant.add_unit(MixerUnit(name="mix", input_port_names=["a"], model=asm1))
    plant.connect("tank.out", "mix.a")
    plant.add_influent("feed", asm1.influent({"SS": 20.0}, Q=100.0), to="tank.in")
    sol = plant.solve((0.0, 1.0), t_eval=jnp.asarray([0.5, 1.0]))
    params = plant.default_parameters()
    columns = measured_columns(plant, sol, [PlantObservable("mix", ["SS", "SO"]),
                                            PlantObservable("mix.out", ["SS", "SO"])], params)
    outlet = np.asarray(plant.stream(sol, "mix.out", params).C)
    for species in ("SS", "SO"):
        column = outlet[:, asm1.species_index[species]]
        np.testing.assert_array_equal(columns[f"mix.{species}"], column)
        np.testing.assert_array_equal(columns[f"mix.out.{species}"], column)
