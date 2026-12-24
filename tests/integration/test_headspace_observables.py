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

from aquakin.plant import (
    InfluentSeries,
    MixerUnit,
    Plant,
    PlantObservable,
    plant_fisher_information,
)
from aquakin.plant.charts import solution_table
from aquakin.plant.digester import ADM1DigesterUnit
from aquakin.plant.performance import (
    EvaluationSettings,
    Limit,
    evaluate_plant,
    evaluate_streams,
    limit_inputs,
    streams_limit_inputs,
)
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
    # Through a mixer, since an evaluation reads the unit that feeds a digester.
    plant.add_unit(MixerUnit(name="mix", input_port_names=["in"], model=adm1))
    plant.connect("mix.out", "digester.feed")
    plant.add_influent("sludge", InfluentSeries.constant(adm1, Q=170.0, **feed), to="mix.in")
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


def test_tables_limits_and_evaluations_read_a_unit_name_as_an_observable_does(digester):
    """#1797: a table, a limit (its inputs and its check) and the effluent
    figures of the digester by its unit name raised for every channel. Each
    gives the observable's values, over a window too, where the state is cut
    to the stream's times."""
    plant, sol = digester
    params = plant.default_parameters()
    channels = ["S_gas_ch4", "S_IN", "COD"]
    want = measured_columns(plant, sol, [PlantObservable("digester", channels)], params)
    table = solution_table(sol, ["digester"], channels)["columns"]
    for channel in channels:
        np.testing.assert_array_equal(
            table[f"digester.{channel}"], want[f"digester.{channel}"], err_msg=channel
        )

    methane = want["digester.S_gas_ch4"]
    assert np.ptp(methane) > 0.0  # a window of other times would read otherwise
    limit, window = Limit("digester", "S_gas_ch4", 10.0, basis="max"), (1.0, 2.0)
    t, _, values, *_ = limit_inputs(plant, sol, params, limit, window)
    np.testing.assert_array_equal(t, [1.0, 2.0])
    np.testing.assert_array_equal(values, methane[1:])
    settings = EvaluationSettings(
        channels=("S_gas_ch4",), roles={"effluent": "digester"}, limits=(limit,), window=window
    )
    ev = evaluate_plant(plant, sol, settings=settings)
    assert ev.compliance[0].value == methane[1:].max()
    # The feed is constant, so the flow-weighted mean over two times is theirs.
    assert ev.effluent["S_gas_ch4"]["mean"] == pytest.approx(methane[1:].mean(), rel=1e-9)


def test_streams_without_the_state_give_the_liquid_and_refuse_the_headspace(digester):
    """Results that hold the streams but not the state (a study with ``states:
    none``) give ``S_IN`` of ``"digester"`` as the outlet's, and refuse its
    ``S_gas_ch4`` naming ``digester.effluent``, which then reads the outlet's 0."""
    plant, sol = digester
    params = plant.default_parameters()
    streams = {"digester": sol.stream("digester")}

    def inputs(stream, channel):
        limit = Limit(stream, channel, 10.0)
        return streams_limit_inputs(plant, sol.t, streams, params, limit)[2]

    np.testing.assert_array_equal(inputs("digester", "S_IN"), _state(plant, sol, "S_IN"))
    with pytest.raises(ValueError, match=r"Name 'digester\.effluent' to read the outlet alone"):
        inputs("digester", "S_gas_ch4")
    np.testing.assert_array_equal(inputs("digester.effluent", "S_gas_ch4"), 0.0)

    settings = EvaluationSettings(
        channels=("S_IN",), limits=(Limit("digester", "S_gas_ch4", 10.0),)
    )
    with pytest.raises(ValueError, match=r"or save every unit's state"):
        evaluate_streams(plant, sol.t, streams, settings=settings)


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
