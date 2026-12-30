"""``Plant.solve`` compiles the plant and solves that, and the solution holds it.

What a user sees: a solve costs a compilation only after an edit, a solution and
a fit stay what they were, and an edit reaches the next solve alone.
"""

import copy
import dataclasses
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import CSTRUnit, MixerUnit, Plant, SetpointSplitter
from aquakin.plant.compiled import CompiledPlant
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.plant import PlantSolution
from aquakin.plant.primary_clarifier import PrimaryClarifier

T_EVAL = jnp.linspace(0.0, 20.0, 5)


def _states(plant, **options):
    return np.asarray(plant.solve((0.0, 20.0), t_eval=T_EVAL, **options).state)


def test_a_solution_holds_the_compiled_plant(cstr_plant):
    """Every solve until an edit gives the same one, with one compiled program."""
    first = cstr_plant.solve((0.0, 20.0), t_eval=T_EVAL)
    second = cstr_plant.solve((0.0, 10.0), t_eval=T_EVAL / 2)
    assert isinstance(first.plant, CompiledPlant)
    assert first.plant is second.plant is cstr_plant.compile()
    assert len(cstr_plant._jit_cache) == len(first.plant._solve_cache.jit) == 1


def test_a_hand_made_solution_compiles_its_plant(cstr_plant):
    """It is then read as it stood, like one from a solve."""
    solved = cstr_plant.solve((0.0, 20.0), t_eval=T_EVAL)
    sol = PlantSolution(t=solved.t, state=solved.state, plant=cstr_plant, params=solved.params)
    assert sol.plant is solved.plant
    before = np.asarray(cstr_plant.stream(sol, "tank.out").C)
    cstr_plant.units["tank"].volume = 50.0
    np.testing.assert_array_equal(np.asarray(cstr_plant.stream(sol, "tank.out").C), before)


def test_an_edit_leaves_the_compiled_plant_solvable(cstr_plant, make_cstr_plant):
    """A compiled plant kept across an edit of its plant, and the plant, are
    each solved as themselves, in either order: they share no program."""
    compiled = cstr_plant.compile()
    before = _states(cstr_plant)
    cstr_plant.units["tank"].volume = 50.0
    smaller = make_cstr_plant()
    smaller.units["tank"].volume = 50.0
    expected = _states(smaller)
    assert not np.allclose(expected, before)
    np.testing.assert_array_equal(_states(cstr_plant), expected)
    np.testing.assert_array_equal(_states(compiled), before)
    np.testing.assert_array_equal(_states(cstr_plant), expected)


def test_an_edit_and_its_undoing_solve_as_at_first(cstr_plant):
    before = _states(cstr_plant)
    tank = cstr_plant.units["tank"]
    tank.volume = 50.0
    assert not np.allclose(_states(cstr_plant), before)
    tank.volume = 100.0
    np.testing.assert_array_equal(_states(cstr_plant), before)


SOLVES = {
    "steady_state": lambda p, q: p.steady_state(q).state,
    "run_to_steady_state": lambda p, q: p.run_to_steady_state(q).state,
    "solve_sensitivity": lambda p, q: p.solve_sensitivity(
        q, ["simple_decay.A_to_B.k"], t_span=(0.0, 5.0))[2],
    "steady_state_sensitivity": lambda p, q: p.steady_state_sensitivity(
        q, output_fn=lambda y: y[:1], wrt=["simple_decay.A_to_B.k"]),
    "gradient": lambda p, q: jax.grad(
        lambda v: p.solve((0.0, 5.0), params=v).state[-1, 0])(q),
    "adjoint_trajectory": lambda p, q: p.adjoint_trajectory(
        ("tank", "A"), (0.0, 5.0), jnp.asarray([1.0, 5.0]), q).lam,
}


@pytest.mark.parametrize("solve", SOLVES.values(), ids=SOLVES.keys())
def test_every_solve_sees_an_edit(solve, cstr_plant, make_cstr_plant):
    """Solved, edited and solved again, a plant gives what one edited before
    its first solve gives."""
    q = cstr_plant.default_parameters()
    before = np.asarray(solve(cstr_plant, q))
    edited = make_cstr_plant()
    for plant in (cstr_plant, edited):
        plant.units["tank"].volume = 50.0
    after = np.asarray(solve(cstr_plant, q))
    np.testing.assert_array_equal(after, np.asarray(solve(edited, q)))
    assert not np.allclose(after, before)


def test_a_fit_is_sampled_on_the_plant_it_was_made_on(cstr_plant):
    """An edit after a fit does not reach the draws of its posterior."""
    k = "simple_decay.A_to_B.k"
    t_obs = jnp.asarray([5.0, 10.0, 20.0])
    truth = cstr_plant.solve((0.0, 20.0), t_eval=t_obs).C_named("tank", "A")
    fit = cstr_plant.calibrate(
        truth[:, None], t_obs, [k], target="tank", observed_channels=["A"],
        loss="nll", sigma=0.05, laplace=True,
    )
    config = aquakin.SamplerConfig(n_chains=2, n_draws=4, n_warmup=4, seed=1)
    draws = cstr_plant.sample_posterior(fit, config=config).params_named[k]
    cstr_plant.units["tank"].volume = 50.0
    np.testing.assert_array_equal(
        cstr_plant.sample_posterior(fit, config=config).params_named[k], draws
    )
    other = Plant("other", time_unit="s")
    with pytest.raises(ValueError, match="plant"):
        other.sample_posterior(fit, config=config)


def test_an_attribute_added_to_a_unit_is_kept_by_the_solution(cstr_plant):
    before = _states(cstr_plant)
    cstr_plant.units["tank"].note = ["leaks"]
    solution = cstr_plant.solve((0.0, 1.0))
    cstr_plant.units["tank"].note.append("mended")
    assert solution.plant.units["tank"].note == ["leaks"]
    np.testing.assert_array_equal(_states(cstr_plant), before)


@dataclasses.dataclass
class _MarkedTank(CSTRUnit):
    def __post_init__(self):
        super().__post_init__()
        self.half = self.volume / 2


def test_a_solve_warns_at_the_users_line_of_an_edit_without_effect(simple_model):
    """The compiled plant is built inside the solve, a level deeper than ``compile``."""
    plant = Plant("marked", time_unit="s")
    plant.add_unit(_MarkedTank("tank", simple_model, 100.0, ["inlet"], conditions={"T": 293.15}))
    plant.add_influent("feed", InfluentSeries.constant(simple_model, {"A": 1.0}, Q=10.0), to="tank")
    plant.units["tank"].volume = 200.0
    with pytest.warns(UserWarning, match=r"'half' is 50.0, but its settings now give 100.0") as caught:
        plant.solve((0.0, 1.0))
    assert [w.filename for w in caught] == [__file__]


def test_the_missing_clock_warning_names_the_users_line(simple_model):
    plant = Plant("clockless")
    plant.add_unit(CSTRUnit("tank", simple_model, 100.0, ["inlet"], conditions={"T": 293.15}))
    plant.add_influent("feed", InfluentSeries.constant(simple_model, {"A": 1.0}, Q=10.0), to="tank")
    with pytest.warns(FutureWarning, match="without time_unit") as caught:
        plant.solve((0.0, 1.0))
    assert [w.filename for w in caught] == [__file__]


def test_a_recycle_warning_is_given_once_whatever_is_edited(simple_model):
    """The one-time checks of the recycle belong to the plant's structure: a
    changed volume compiles the plant again but does not repeat their warning."""
    plant = Plant("loop", time_unit="s", recycle_passes=1, recycle_tol=None)
    plant.add_unit(CSTRUnit("tank", simple_model, 100.0, ["inlet"], conditions={"T": 293.15}))
    plant.add_unit(MixerUnit("mix", ["fresh", "back"], simple_model))
    plant.add_unit(SetpointSplitter(
        "split", simple_model, output_port_flows={"back": 30.0}, remainder_port="out"
    ))
    plant.connect("mix", "split")
    plant.connect("split.back", "mix.back")
    plant.connect("split.out", "tank.inlet")
    plant.add_influent("feed", InfluentSeries.constant(simple_model, {"A": 1.0}, Q=10.0), to="mix.fresh")
    plant.solve((0.0, 1.0))
    checked = plant._checked_once
    assert checked == {"flow affinity", "recycle convergence"}
    plant.units["tank"].volume = 50.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a repeated check would warn again
        sol = plant.solve((0.0, 1.0))
    assert sol.plant._checked_once is checked


def test_a_setting_edited_to_an_invalid_value_gets_the_constructor_s_message(simple_model):
    plant = Plant("p")
    clarifier = PrimaryClarifier("prim", simple_model, 900.0, settling_species=("A",))
    plant.add_unit(clarifier)
    plant.add_influent("feed", InfluentSeries.constant(simple_model, Q=1e4), to="prim")
    plant.solve((0.0, 0.1))
    clarifier.t_m = 0.125
    with pytest.raises(ValueError, match=r"initial_flow .* must be given"):
        plant.solve((0.0, 0.1))


def _fill(plant, model):
    plant.add_unit(CSTRUnit("tank", model, volume=10.0, input_port_names=["in"],
                            conditions={"T": 293.15}))
    plant.add_influent("feed", model.influent({"A": 1.0}, Q=1.0), to="tank")


class _TwiceAsFull(Plant):
    def initial_state(self):
        return 2.0 * super().initial_state()


def _refilled(plant):
    usual = plant.initial_state
    plant.initial_state = lambda: 2.0 * usual()
    return plant


NOT_USED = "plant 'own' has its own '{}', which is not used here".format


@pytest.mark.parametrize("make", [lambda: _TwiceAsFull("own", time_unit="d"),
                                  lambda: _refilled(Plant("own", time_unit="d"))],
                         ids=["subclass", "assigned"])
def test_a_method_of_the_users_own_that_a_solve_does_not_use_is_named(simple_model, make):
    """A solve runs on the compiled plant, which starts from ``Plant.initial_state``."""
    plant = make()
    _fill(plant, simple_model)
    with pytest.warns(UserWarning, match=NOT_USED("initial_state")) as caught:
        sol = plant.solve((0.0, 0.1), t_eval=jnp.array([0.0, 0.1]))
    assert [w.filename for w in caught] == [__file__]
    np.testing.assert_allclose(sol.state[0], plant.initial_state() / 2.0, rtol=1e-12)
    copied = copy.deepcopy(sol.plant)
    with pytest.warns(UserWarning, match=NOT_USED("initial_state")) as caught:
        copied.solve((0.0, 0.1))
        copied.solve((0.0, 0.1))
    assert len(caught) == 1  # said once


def test_a_method_assigned_after_a_solve_is_named_and_then_forgotten(simple_model):
    """Nothing the plant is compiled from changed, so the next solve compiles nothing."""
    plant = Plant("own", time_unit="d")
    _fill(plant, simple_model)
    compiled = plant.solve((0.0, 0.1)).plant
    _refilled(plant)
    with pytest.warns(UserWarning, match=NOT_USED("initial_state")):
        assert plant.solve((0.0, 0.1)).plant is compiled
    del plant.initial_state
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning fails the test
        plant.solve((0.0, 0.1))


def test_a_method_of_the_users_own_that_made_no_difference_is_not_named(simple_model):
    """An own ``solve`` is the one its caller gets, and a solve given ``y0=`` and
    ``params=``, as the warning says, starts from nothing of the plant's. A fit runs
    solves itself, and there the own one is named."""
    t_eval = jnp.array([0.05, 0.1])

    class Short(_TwiceAsFull):
        def default_parameters(self):
            return 1.0 * super().default_parameters()

        def solve(self, t_span=(0.0, 0.1), **options):
            return super().solve(t_span, **{"t_eval": t_eval, **options})

    plant, usual = Short("own", time_unit="d"), Plant("own", time_unit="d")
    for each in (plant, usual):
        _fill(each, simple_model)
    y0 = usual.initial_state()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning fails the test
        sol = plant.solve(y0=y0, params=usual.default_parameters())
        plant.steady_state(y0=y0, params=usual.default_parameters())
    expected = usual.solve((0.0, 0.1), t_eval=t_eval, y0=y0)
    np.testing.assert_array_equal(sol.state, expected.state)
    with pytest.warns(UserWarning, match=NOT_USED("solve")):
        plant.calibrate(sol.state[:, :1], t_eval, [usual.parameter_names()[0]], target="tank.out",
                        observed_channels=[simple_model.species[0]], t_span=(0.0, 0.1), y0=y0)


def test_a_subclass_that_only_adds_methods_is_not_warned_of(simple_model):
    class Named(Plant):
        def label(self):
            return self.name

        def add_influent(self, *args, **kwargs):
            return super().add_influent(*args, **kwargs)

    plant = Named("own", time_unit="d")
    _fill(plant, simple_model)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning fails the test
        plant.solve((0.0, 0.1))


def test_an_edit_called_on_a_compiled_plant_says_where_to_make_it(simple_model):
    plant = Plant("own", time_unit="d")
    _fill(plant, simple_model)
    compiled = plant.compile()
    with pytest.raises(AttributeError, match="has no 'add_unit', since it is never changed: call it on the Plant"):
        compiled.add_unit(None)
    with pytest.raises(AttributeError, match="'CompiledPlant' object has no attribute 'nonsense'"):
        _ = compiled.nonsense
    assert not hasattr(compiled, "_nonsense")
