"""A tank group's own port (``basin.out``) names a stream wherever one is named:
read, observed, fitted, ranked, and in a study (#2138).

The port is the outlet of the group's recycle splitter, ``basin_recycle.out``,
an ordinary ``"unit.port"``. So each entry point must give the numbers for one
that it gives for the other, bit for bit. (Each test runs its entry point under
both names; the fits and profiles take 15 to 25 s, nearly all compiling.)
"""

import shutil

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import OptimizerConfig
from aquakin.plant import (
    ActivatedSludgeTank,
    Plant,
    RatioSplitter,
    SensorSet,
    TankZone,
    UnknownPortError,
    plant_fisher_information,
    plant_profile_likelihood,
    plant_rank_sensor_sets,
)
from aquakin.plant.performance import EvaluationSettings, Limit
from aquakin.plant.saved.index import plant_units
from aquakin.plant.units import GroupLayout
from aquakin.study import (
    plant_choices,
    preview_table,
    run_study,
    study_results,
    write_trajectory,
)
from tests.conftest import FIXTURES
from tests.helpers import write_study

GROUP, MEMBER = "basin.out", "basin_recycle.out"
K = "decay_chain.k1"
FREE = [K, "decay_chain.k2"]
TIMES = np.array([2.0, 5.0, 10.0])
SIGMA = 0.01
ONE_START = OptimizerConfig(n_starts=1, max_iter=15)


def _tank_plant(model):
    """Two zones of 50 m³ with an internal recycle, fed A."""
    plant = Plant("tank", time_unit="s")
    zones = [TankZone("a", 50.0), TankZone("b", 50.0)]
    plant.add_unit(
        ActivatedSludgeTank("basin", model, zones, conditions={"T": 293.15}, internal_recycle=10.0)
    )
    plant.add_influent("feed", model.influent({"A": 1.0}, Q=10.0), to="basin.in")
    return plant


@pytest.fixture(scope="module")
def chain():
    return aquakin.load_model_from_file(FIXTURES / "decay_chain.yaml")


@pytest.fixture(scope="module")
def tank(chain):
    """The plant, its solution at :data:`TIMES` and noisy data of its outlet."""
    plant = _tank_plant(chain)
    sol = plant.solve((0.0, 10.0), t_eval=jnp.asarray(TIMES))
    clean = np.asarray(plant.stream(sol, MEMBER).C)[:, :2]
    return plant, sol, clean + np.random.default_rng(0).normal(0.0, SIGMA, clean.shape)


@pytest.fixture(scope="module")
def project(tank, tmp_path_factory):
    """The same plant as a project, and its data under both names of the port."""
    folder = tmp_path_factory.mktemp("group") / "project"
    (folder / "models").mkdir(parents=True)
    shutil.copy(FIXTURES / "decay_chain.yaml", folder / "models" / "decay_chain.yaml")
    model = aquakin.load_model_from_file(folder / "models" / "decay_chain.yaml")
    _tank_plant(model).to_spec(folder / "flowsheet.yaml")
    data = tank[2]
    columns = {f"{p}.{s}": data[:, j] for p in (GROUP, MEMBER) for j, s in enumerate("AB")}
    write_trajectory(folder / "data.csv", TIMES, columns)
    return folder


def _observed(port):
    return [(port, ["A", "B"])]


def _fisher(plant, data, port, **kw):
    return plant_fisher_information(plant, _observed(port), TIMES, FREE, sigma=SIGMA, **kw).matrix


def _rank(plant, data, port):
    sets = [SensorSet(_observed(port), sigma=SIGMA)]
    return plant_rank_sensor_sets(plant, sets, TIMES, FREE)[0].value


def _fit(plant, data, port):
    return plant.calibrate(
        data, TIMES, FREE, observables=_observed(port), optimizer=ONE_START
    ).params


def _profile(plant, data, port):
    return plant_profile_likelihood(
        plant,
        data,
        TIMES,
        FREE,
        profile_param=K,
        grid=np.array([0.098, 0.1, 0.102]),
        observables=_observed(port),
        sigma=SIGMA,
    ).delta_loss


CALLS = {
    "fisher": _fisher,
    "calibrate": _fit,
    "profile": _profile,
    "rank": _rank,
}


@pytest.mark.parametrize("call", CALLS)
def test_a_call_gives_the_same_for_the_tanks_port_as_for_its_members(tank, call):
    plant, _, data = tank
    expected = np.asarray(CALLS[call](plant, data, MEMBER))
    assert np.any(expected != 0.0)
    np.testing.assert_array_equal(np.asarray(CALLS[call](plant, data, GROUP)), expected)


def test_a_stream_registered_at_the_tanks_port_is_observed(chain, tank):
    """A registered name may stand for the group's port, as it does for a unit's."""
    plant = _tank_plant(chain)
    plant.register_stream("effluent", GROUP)
    data = tank[2]
    np.testing.assert_array_equal(
        np.asarray(_fisher(plant, data, "effluent")), np.asarray(_fisher(plant, data, MEMBER))
    )


def _time():
    return {"t_span": [0, 10], "t_eval": TIMES.tolist()}


def _fit_settings(port):
    return {
        "observables": [{"stream": port, "channels": ["A", "B"]}],
        "free": FREE,
        "data": "../../data.csv",
        "sigma": SIGMA,
        "max_iter": 15,
    }


def _studies(port):
    observables = [{"stream": port, "channels": ["A", "B"]}]
    saved = {"streams": [port], "observables": observables, "boundaries": False}
    design = {"free": FREE, "t_obs": TIMES.tolist()}
    return {
        "simulate": {"kind": "simulate", "time": _time(), **saved},
        "steady": {"kind": "simulate", **saved},
        "scenarios": {"kind": "scenarios", "scenarios": {"fast": {K: 0.2}}, **saved},
        "fisher": {"kind": "fisher", "observables": observables, "sigma": SIGMA, **design},
        "calibrate": {"kind": "calibrate", **_fit_settings(port)},
        "profile": {"kind": "profile", "profile": K, "grid": [0.098, 0.1, 0.102], **_fit_settings(port)},
        "rank": {
            "kind": "rank",
            "candidates": [{"name": "c", "observables": observables, "sigma": SIGMA}],
            **design,
        },
    }


#: What a run records of itself rather than of its results.
_RECORDS = {"index.yaml", "summary.yaml"}


def _tables(folder, port):
    """Every result file of a study by name, ``port`` written as the group's."""
    results = folder / "results"
    return {
        p.relative_to(results).as_posix(): p.read_text().replace(port, GROUP)
        for p in results.rglob("*")
        if p.is_file() and p.name not in _RECORDS
    }


@pytest.mark.parametrize("name", _studies(GROUP))
def test_a_study_gives_the_same_for_the_tanks_port_as_for_its_members(project, name):
    got = {}
    for port in (GROUP, MEMBER):
        folder = write_study(project, f"{name}_{port.split('.')[0]}", _studies(port)[name])
        assert run_study(folder).state == "fresh"
        got[port] = _tables(folder, port)
    assert got[GROUP] == got[MEMBER]
    assert any(GROUP in text for text in got[MEMBER].values()) or name in ("fisher", "rank", "profile")


def test_a_study_of_the_tanks_port_is_read_back_with_its_units(project):
    folder = write_study(project, "units", _studies(GROUP)["steady"])
    run_study(folder)
    got = study_results(folder)
    member = plant_units(Plant.from_spec(project / "flowsheet.yaml"), [MEMBER])[0][MEMBER]
    assert got["units"] == {GROUP: member}
    assert set(got["measured"][GROUP]) == {"A", "B"}


def test_a_study_is_offered_the_tanks_port_and_its_data_columns_match_it(project):
    choices = plant_choices(project / "flowsheet.yaml")
    assert choices["streams"][-1] == GROUP
    assert choices["channels"][GROUP] == choices["channels"][MEMBER]
    matched = preview_table(project / "data.csv", project / "flowsheet.yaml")["data"]
    assert matched[f"{GROUP}.A"] == {"stream": GROUP, "channel": "A", "unit": "mol/L"}


def test_a_port_the_tank_does_not_have_names_the_ones_it_has(tank):
    plant, sol, _ = tank
    message = r"Unit 'basin' has no source port 'overflow'; available: \['out'\]"
    with pytest.raises(UnknownPortError, match=message):
        plant.stream(sol, "basin.overflow")
    with pytest.raises(UnknownPortError, match=message):
        plant_fisher_information(plant, [("basin.overflow", ["A"])], TIMES, FREE, sigma=SIGMA)


def test_the_tanks_name_alone_is_answered_with_its_port(tank):
    """Neither reading nor observing takes a group by name alone; each names the port."""
    plant, sol, data = tank
    message = r"'basin' is a group of units; name its output port: \['basin.out'\]"
    with pytest.raises(KeyError, match=message):
        plant.stream(sol, "basin")
    with pytest.raises(KeyError, match=message):
        _fisher(plant, data, "basin")


def test_a_misspelled_tank_is_answered_with_the_tank(tank):
    plant, _, data = tank
    with pytest.raises(KeyError, match=r"Unknown unit 'basn' in target .*Did you mean: basin\b"):
        _fisher(plant, data, "basn.out")


def test_a_name_registered_at_the_tank_alone_is_read_by_every_route(chain, tank):
    """``register_stream("eff", "basin")`` stands for the tank's one outlet in a
    solution's stream, an observable and a fit alike."""
    plant = _tank_plant(chain)
    plant.register_stream("eff", "basin")
    _, reference, data = tank
    sol = plant.solve((0.0, 10.0), t_eval=jnp.asarray(TIMES))
    np.testing.assert_array_equal(
        np.asarray(plant.stream(sol, "eff").C), np.asarray(tank[0].stream(reference, MEMBER).C)
    )
    for call in (_fisher, _fit):
        np.testing.assert_array_equal(
            np.asarray(call(plant, data, "eff")), np.asarray(call(plant, data, MEMBER))
        )


class _TwoOutlets:
    """A group of one splitter, with two outlets."""

    def __init__(self, model):
        self.model = model
        self.name = "pair"
        self.input_ports = ["in"]
        self.output_ports = ["x", "y"]

    def layout(self):
        return GroupLayout(
            units=(RatioSplitter("pair_split", self.model, {"x": 0.5, "y": 0.5}),),
            connections=(),
            inputs={"in": "pair_split.in"},
            outputs={"x": "pair_split.x", "y": "pair_split.y"},
        )


def test_a_group_of_two_outlets_named_alone_has_no_units(chain):
    """It names no one stream, so it is left out, as a stream the plant lacks is."""
    plant = Plant("two", time_unit="s")
    plant.add_unit(_TwoOutlets(chain))
    assert list(plant_units(plant, ["pair", "pair.y"])[0]) == ["pair.y"]


def test_a_limit_is_judged_on_the_tanks_port(tank):
    """A permit's largest value on ``basin.out`` is that of the stream itself."""
    plant, sol, _ = tank
    limits = tuple(Limit(port, "B", 1e-3, basis="max") for port in (GROUP, MEMBER))
    group, member = plant.evaluate(sol, settings=EvaluationSettings(limits=limits)).compliance
    assert group.value == member.value == float(plant.stream(sol, MEMBER).C_named("B").max())
    assert group.passed is False and group.unit == member.unit != ""
