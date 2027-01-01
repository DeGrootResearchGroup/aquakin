"""``plant.steady_state().solution`` reads as the one of ``run_to_steady_state()``.

It is made when it is read, so the result keeps what it had: its cost, its behaviour
under ``jit``, ``grad`` and ``vmap``, and being copied and pickled.
"""

import copy
import dataclasses
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import IdealClarifier, InfluentExpression, SetpointSplitter
from aquakin.plant.balance import unit_terms
from aquakin.plant.charts import solution_table
from aquakin.plant.results import PlantSolution, SteadyStateResult
from tests.helpers import constant_feed, count_calls

FEED = {"SI": 30.0, "SS": 70.0, "XI": 50.0, "XS": 200.0, "XB_H": 30.0, "SNH": 30.0,
        "SND": 7.0, "XND": 10.0, "SALK": 7.0}


def _works(asm1, feed):
    """An aerated tank, a clarifier and a sludge return: enough for a sludge age."""
    plant = aquakin.Plant("works", time_unit="d")
    plant.add_unit(aquakin.CSTRUnit("aeration", asm1, volume=3000.0,
                                    input_port_names=["feed", "ras"],
                                    conditions={"T": 288.15},
                                    aeration=aquakin.Aeration(kla=200.0)))
    plant.add_unit(IdealClarifier("clarifier", asm1, underflow_Q=4100.0))
    plant.add_unit(SetpointSplitter("split", asm1, {"ras": 4000.0}, remainder_port="was"))
    plant.add_influent("feed", feed, to="aeration.feed")
    plant.connect("aeration", "clarifier")
    plant.connect("clarifier.underflow", "split")
    plant.connect("split.ras", "aeration.ras")
    plant.register_stream("effluent", "clarifier.overflow")
    plant.register_stream("wastage", "split.was")
    plant.register_stream("ras", "split.ras")
    return plant


@pytest.fixture(scope="module")
def works(asm1):
    return _works(asm1, asm1.influent(FEED, Q=4000.0))


@pytest.fixture(scope="module")
def steady(works):
    return works.steady_state()


def _figures(plant, solution):
    """Every number ``evaluate`` gives of ``solution`` but the notes."""
    ev = plant.evaluate(solution)
    assert ev.sludge["SRT"] > 0.0
    return {
        f"{part}.{key}": value
        for part in ("energy", "oxygen", "sludge")
        for key, value in getattr(ev, part).items()
        if isinstance(value, float)
    } | {f"{c}.{k}": v[k] for c, v in ev.effluent.items() for k in ("mean", "load")}


def test_it_reads_as_the_solution_of_the_run_to_the_same_state(works, steady):
    """The streams, a unit by name and the evaluation agree with a forward run's."""
    run = works.run_to_steady_state(tol=1e-8, rtol=1e-8)
    assert steady.converged and run.converged
    for name in ("effluent", "wastage"):
        ours, theirs = (works.stream(r.solution, name) for r in (steady, run))
        np.testing.assert_allclose(ours.Q, theirs.Q, rtol=1e-6)
        np.testing.assert_allclose(ours.C, theirs.C, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(steady.solution.C_named("aeration", "SNH"),
                               run.solution.C_named("aeration", "SNH"), rtol=1e-4)
    ours, theirs = (_figures(works, r.solution) for r in (steady, run))
    assert ours.keys() == theirs.keys() and len(ours) > 15
    for key, value in ours.items():
        assert value == pytest.approx(theirs[key], rel=1e-4, abs=1e-6), key


def test_it_is_made_when_read_and_once(make_cstr_plant, monkeypatch):
    plant = make_cstr_plant()
    made = count_calls(monkeypatch, PlantSolution, "__post_init__")
    ss = plant.steady_state()
    assert made == []
    assert ss.solution is ss.solution
    assert len(made) == 1


def test_it_holds_the_parameters_and_the_plant_solved(make_cstr_plant, simple_model):
    """Not the plant's defaults, and not the plant as edited since."""
    plant = make_cstr_plant()
    params = plant.parameter_values({f"{simple_model.name}.A_to_B.k": 0.3})
    ss = plant.steady_state(params)
    plant.units["tank"].volume = 1.0
    out = plant.stream(ss.solution, "tank.out")
    np.testing.assert_array_equal(ss.solution.params, params)
    assert float(out.C[0, 0]) == pytest.approx(1.0 / (1.0 + 0.3 * 10.0), rel=1e-6)
    assert ss.solution.plant.units["tank"].volume == 100.0


def test_its_influents_are_read_at_the_influent_time(simple_model):
    """The flow doubles at t = 50; each solution has the flow its state was found at."""
    plant = aquakin.Plant("step", time_unit="s")
    plant.add_unit(aquakin.CSTRUnit("tank", simple_model, 100.0, ["inlet"], {"T": 293.15}))
    plant.add_influent("feed", InfluentExpression(
        simple_model, Q="10 + 10*step(t - 50)", composition={"A": 1.0}), to="tank")
    for time, flow in ((0.0, 10.0), (80.0, 20.0)):
        sol = plant.steady_state(influent_time=time).solution
        out = plant.stream(sol, "tank.out")
        assert sol.t.tolist() == [time]
        assert float(out.Q[0]) == flow
        assert float(out.C[0, 0]) == pytest.approx(1.0 / (1.0 + 0.1 * 100.0 / flow), rel=1e-6)


def test_under_a_design_every_reader_takes_the_overridden_influent(asm1, works):
    """An influent load given as ``design`` evaluates as a plant fed that load does."""
    strong = FEED | {"SNH": 45.0, "SS": 100.0}
    fed = asm1.influent(strong, Q=5000.0)
    at_zero = fed.at(0.0)
    design = {"influent": {"feed": {"Q": at_zero.Q, "C": at_zero.C}}}
    by_design = works.steady_state(design=design).solution
    design["influent"]["feed"]["Q"] = 1.0  # the caller's next case
    other = _works(asm1, fed)
    plain = other.steady_state().solution
    ours, theirs = _figures(works, by_design), _figures(other, plain)
    assert ours.keys() == theirs.keys()
    for key, value in ours.items():
        assert value == pytest.approx(theirs[key], rel=1e-6, abs=1e-8), key
    assert works.sludge_age(by_design).influent_flow == pytest.approx(5000.0)


def test_a_design_reaches_the_saved_influents_the_charts_and_the_units_terms(
        simple_model, tmp_path):
    """What is saved and drawn of the feed, and what each unit is fed, is the override."""
    plant = aquakin.Plant("one", time_unit="d")
    plant.add_unit(aquakin.CSTRUnit("tank", simple_model, 100.0, ["inlet"], {"T": 293.15}))
    plant.add_influent("feed", constant_feed(simple_model), to="tank")
    design = {"influent": {"feed": {"Q": 20.0, "C": jnp.asarray([3.0, 0.0])}}}
    sol = plant.steady_state(design=design).solution
    sol.save(tmp_path / "run")
    table = aquakin.load_results(tmp_path / "run").read("streams")["columns"]
    assert list(table["feed.Q"]) == [20.0] and list(table["feed.A"]) == [3.0]
    assert solution_table(sol, ["feed"], ["A"])["columns"]["feed.A"].tolist() == [3.0]
    fed = unit_terms(plant, sol, sol.params, ["tank"],
                     lambda unit, t, state, inputs, signals, params: inputs["inlet"].Q)
    assert fed["tank"].tolist() == [20.0]


@pytest.mark.parametrize("options, method, converged", [
    ({}, "ptc", True),
    ({"max_iter": 1}, "ptc->forward", True),
    ({"max_iter": 1, "fallback": False}, "ptc", False),
], ids=["ptc", "forward", "not_converged"])
def test_every_route_gives_one(make_cstr_plant, options, method, converged):
    """A state the forward fallback found, and one that did not converge, too: each
    solution is of the state returned, at the influents' time and not the run's."""
    ss = make_cstr_plant().steady_state(tol=1e-10, **options)
    assert (ss.method, ss.converged) == (method, converged)
    np.testing.assert_array_equal(ss.solution.state, np.asarray(ss.state)[None, :])
    assert ss.solution.t.tolist() == [0.0]


def test_reading_it_under_grad_gives_the_stream_s_gradient(make_cstr_plant):
    """The outlet of the tank is A = 1 / (1 + k tau), tau = 10: dA/dk = -tau A^2."""
    plant = make_cstr_plant()
    params = plant.default_parameters()

    def outlet(p):
        return plant.steady_state(p).solution.stream("tank.out").C[0, 0]

    for gradient in (jax.grad(outlet), jax.jit(jax.grad(outlet))):
        assert float(gradient(params)[0]) == pytest.approx(-10.0 * 0.5**2, rel=1e-6)
    both = jax.vmap(outlet)(jnp.stack([params, params.at[0].set(0.3)]))
    np.testing.assert_allclose(both, [0.5, 0.25], rtol=1e-6)


def test_a_trace_that_does_not_read_it_holds_nothing_of_it(make_cstr_plant, monkeypatch):
    plant = make_cstr_plant()
    made = count_calls(monkeypatch, PlantSolution, "__post_init__")
    jax.make_jaxpr(jax.grad(lambda p: plant.steady_state(p).state[0]))(plant.default_parameters())
    assert made == []


@pytest.mark.parametrize("read_first", [False, True])
def test_the_result_still_pickles_and_copies(make_cstr_plant, read_first):
    """A pickled result has its numbers and no solution, since a plant cannot be pickled;
    a copy reads the same solution."""
    ss = make_cstr_plant().steady_state()
    if read_first:
        assert ss.solution.t.shape == (1,)
    back = pickle.loads(pickle.dumps(ss))
    np.testing.assert_array_equal(back.state, ss.state)
    assert (back.iterations, back.residual, back.solution) == (ss.iterations, ss.residual, None)
    for copied in (copy.copy(ss), copy.deepcopy(ss)):
        assert copied.solution is ss.solution


def test_a_result_made_by_hand_has_the_solution_it_is_given():
    bare = SteadyStateResult(state=jnp.zeros(1), converged=True)
    assert bare.solution is None
    assert [f.name for f in dataclasses.fields(bare)][3] == "solution"
    given = object()
    assert SteadyStateResult(state=jnp.zeros(1), converged=True, solution=given).solution is given
