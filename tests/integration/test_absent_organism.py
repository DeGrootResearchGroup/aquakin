"""An organism that is neither fed nor seeded stays at exactly zero (#2070).

Its rate is zero while it is zero, so zero is the exact solution. The implicit
step's linear solve used to leave round-off there, which grew into a full
population wherever the tank could support one.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import Aeration, CSTRUnit, Plant, PlantSensitivitySettings, SetpointSplitter

_FEED = {"SI": 30.0, "SS": 60.0, "XS": 200.0, "SNH": 30.0, "XB_H": 5.0, "SALK": 7.0}


def _tank(asm1, time_unit="d"):
    """An aerated 4,000 m3 tank on 1,000 m3/d without nitrifiers, seeded with none."""
    per_day = {"d": 1.0, "s": 86400.0}[time_unit]
    plant = Plant("tank", time_unit=time_unit)
    plant.add_unit(CSTRUnit("tank", asm1, volume=4000.0, input_port_names=["in"],
                            conditions={"T": 293.15},
                            aeration=Aeration(kla=100.0 / per_day, do_sat=8.0)))
    plant.add_influent("feed", asm1.influent(_FEED, Q=1000.0, T=293.15), to="tank.in")
    i = asm1.species_index["XB_A"]
    return plant, plant.initial_state().at[i].set(0.0), i, per_day


@pytest.mark.parametrize("options", [
    {},
    {"integrator": aquakin.IntegratorConfig(order=5)},
    {"integrator": aquakin.IntegratorConfig(colored_jacobian=True)},
    {"integrator": aquakin.IntegratorConfig(persistent_newton=True)},
    {"integrator": aquakin.IntegratorConfig(reuse_jacobian=True)},
    {"forward_fast": True},
], ids=["default", "order 5", "coloured", "persistent", "reused", "forward_fast"])
def test_no_solver_grows_an_unseeded_organism(asm1, options):
    """1,000 d is long enough for round-off to become 4 g/m3 of nitrifiers, which
    took ammonia from 20.9 to 0.65 with ``order=5`` and ``forward_fast``."""
    plant, y0, i, _ = _tank(asm1)
    state = np.asarray(plant.solve((0.0, 1000.0), y0=y0, t_eval=jnp.array([30.0, 1000.0]),
                                   rtol=1e-6, **options).state)
    np.testing.assert_array_equal(state[:, i], 0.0)
    assert state[-1, asm1.species_index["SNH"]] == pytest.approx(20.930, abs=2e-3)


def test_a_clock_in_seconds_grows_none_either(asm1):
    plant, y0, i, per_day = _tank(asm1, "s")
    state = plant.solve((0.0, 3000.0 * per_day), y0=y0, rtol=1e-4).state
    assert state[-1, i] == 0.0


def test_a_seed_still_grows(asm1):
    """The other side: the smallest seed is a population, and grows to the same
    nitrifying state as any other."""
    plant, y0, i, _ = _tank(asm1)
    state = plant.solve((0.0, 3000.0), y0=y0.at[i].set(1e-12), rtol=1e-6).state
    assert state[-1, i] == pytest.approx(3.980, abs=0.01)


@pytest.mark.parametrize("corrector", ["staggered", "simultaneous"])
def test_the_sensitivity_solve_grows_none(asm1, corrector):
    """The state stays at zero, and so does its sensitivity to its own growth rate."""
    plant, y0, i, _ = _tank(asm1)
    _, ys, S = plant.solve_sensitivity(
        plant.default_parameters(), ["asm1.muA"], t_span=(0.0, 1000.0), y0=y0,
        settings=PlantSensitivitySettings(corrector=corrector))
    assert ys[-1, i] == 0.0
    np.testing.assert_array_equal(S[-1], 0.0)


def test_the_derivative_with_a_kept_jacobian_grows_none(asm1):
    """``reuse_jacobian`` differentiates each stage by a linear solve of its own. By the
    growth rate of the heterotrophs every other state moves, and the absent organism
    does not."""
    plant, y0, i, _ = _tank(asm1)
    params, muH = plant.default_parameters(), plant.parameter_index("asm1.muH")

    def end(value):
        return plant.solve(
            (0.0, 1000.0), y0=y0, params=params.at[muH].set(value),
            integrator=aquakin.IntegratorConfig(reuse_jacobian=True),
            diff=aquakin.DifferentiationConfig(mode="forward", method="through_solve")).state[-1]

    slope = jax.jacfwd(end)(params[muH])
    assert slope[i] == 0.0
    assert abs(slope[asm1.species_index["SS"]]) > 0.1


def test_a_recycle_carries_none(asm1):
    """Two tanks in a loop: the organism's states couple to each other, so no single
    row is alone, and together they still stay at zero. ``steady_state`` finds the
    state without it, which it used to report as not converged."""
    plant = Plant("loop", time_unit="d")
    for name, ports, kla in (("anoxic", ["in", "recycle"], None), ("aerobic", ["in"], 100.0)):
        plant.add_unit(CSTRUnit(name, asm1, volume=2000.0, input_port_names=ports,
                                conditions={"T": 293.15},
                                aeration=None if kla is None else Aeration(kla=kla, do_sat=8.0)))
    plant.add_unit(SetpointSplitter("split", asm1, {"recycle": 3000.0}, remainder_port="out"))
    plant.connect("anoxic", "aerobic")
    plant.connect("aerobic", "split")
    plant.connect("split.recycle", "anoxic.recycle")
    plant.add_influent("feed", asm1.influent(_FEED, Q=1000.0, T=293.15), to="anoxic.in")
    y0 = plant.initial_state()
    absent = jnp.array([e["XB_A"] for e in plant._named_positions().values() if "XB_A" in e])
    y0 = y0.at[absent].set(0.0)
    assert len(absent) == 2
    solved = plant.solve((0.0, 1000.0), y0=y0, integrator=aquakin.IntegratorConfig(order=5))
    np.testing.assert_array_equal(solved.state[-1, absent], 0.0)
    steady = plant.steady_state(y0=y0, fallback=False)
    assert steady.converged
    np.testing.assert_array_equal(steady.state[absent], 0.0)


def test_the_gradient_by_the_zero_seed_is_not_zero(asm1):
    """The seed's own derivative has a nonzero right-hand side, so the exact zero of
    the state does not make it zero: more nitrifiers, less ammonia. Both routes give
    the slope of the solve itself from a zero seed to a small one (#2076)."""
    plant, y0, i, _ = _tank(asm1)
    ammonia = asm1.species_index["SNH"]

    def outcome(seed, **options):
        return plant.solve((0.0, 8.0), y0=y0.at[i].set(seed), rtol=1e-8,
                           params=plant.default_parameters(), **options).state[-1, ammonia]

    reverse = float(jax.grad(outcome)(0.0))
    through = aquakin.DifferentiationConfig(mode="forward", method="through_solve")
    forward = float(jax.jacfwd(lambda s: outcome(s, diff=through))(0.0))
    slope = float(outcome(1e-5) - outcome(0.0)) / 1e-5
    assert slope < -100.0
    assert forward == pytest.approx(reverse, rel=1e-5)
    assert reverse == pytest.approx(slope, rel=1e-3)


_LINEAR = """
model: {name: linear_growth, version: "1.0", description: "Growth and decay.", references: []}
species:
  - {name: X, description: "Organism", units: g/m3, default_concentration: 1.0}
  - {name: P, description: "Product of its growth", units: g/m3, default_concentration: 1.0}
conditions:
  - {name: T, description: "Temperature, unused", units: K, default: 293.15}
reactions:
  - name: seeding
    description: "A steady supply of the organism, off by default."
    rate: "source"
    parameters: {source: {value: 0.0, units: g/m3/d}}
    stoichiometry: {X: 1}
  - name: growth
    description: "First-order growth."
    rate: "mu * [X]"
    parameters: {mu: {value: 0.9, units: 1/d}}
    stoichiometry: {X: 1, P: 1}
  - name: decay
    description: "First-order decay."
    rate: "b * [X]"
    parameters: {b: {value: 0.4, units: 1/d}}
    stoichiometry: {X: -1}
"""


@pytest.fixture(scope="module")
def linear(tmp_path_factory):
    path = tmp_path_factory.mktemp("linear") / "linear.yaml"
    path.write_text(_LINEAR)
    return aquakin.load_model_from_file(path)


@pytest.mark.parametrize("mode", ["reverse", "forward"])
def test_the_gradient_by_the_zero_seed_is_exact(linear, mode):
    """An organism at 0 that grows at ``mu`` and decays at ``b``, with no clip:
    ``dX/dX0 = exp((mu - b) t)`` and ``dP/dX0 = mu / (mu - b) (exp((mu - b) t) - 1)``.
    ``dtmax`` is there because the state never moves, so nothing else holds the
    steps to the derivative's accuracy."""
    diff = aquakin.DifferentiationConfig(mode=mode, method="through_solve")
    reactor = aquakin.BatchReactor(linear, linear.default_conditions(), settings=aquakin.SolverSettings(
        rtol=1e-9, integrator=aquakin.IntegratorConfig(dtmax=0.02), diff=diff))
    t = 6.0

    def end(seed):
        return reactor.solve(jnp.array([seed, 0.0]), (0.0, t)).C[-1]

    transform = jax.jacfwd if mode == "forward" else jax.jacrev
    grown = np.exp(0.5 * t)
    np.testing.assert_allclose(transform(end)(0.0), [grown, 1.8 * (grown - 1.0)], rtol=1e-6)


@pytest.mark.parametrize("where", ["reactor", "staggered", "simultaneous"])
def test_the_sensitivity_to_a_zero_supply_is_exact(linear, where):
    """A supply of the organism that is off: the state stays at exactly 0, while its
    sensitivity to that supply is ``(exp(r t) - 1) / r``, with ``r`` the net growth
    rate (less the dilution in the tank). The same factorization solves for both,
    and ``X`` couples to nothing else, so the zero must be read from each right-hand
    side: read from the matrix alone, the sensitivity would be 0 too."""
    t = 6.0
    if where == "reactor":
        r = 0.5
        reactor = aquakin.BatchReactor(linear, linear.default_conditions(),
                                       settings=aquakin.SolverSettings(rtol=1e-9))
        sol, S = reactor.solve_sensitivity(
            jnp.zeros(2), (0.0, t), params=linear.default_parameters(),
            sens_params=["seeding.source", "growth.mu"])
        state, sens = sol.C[-1], S[-1]
    else:
        r = 0.4
        plant = Plant("tank", time_unit="d")
        plant.add_unit(CSTRUnit("tank", linear, volume=1000.0, input_port_names=["in"],
                                conditions={"T": 293.15}))
        plant.add_influent("feed", linear.influent({"X": 0.0, "P": 0.0}, Q=100.0), to="tank.in")
        _, ys, S = plant.solve_sensitivity(
            plant.default_parameters(), ["linear_growth.seeding.source", "linear_growth.growth.mu"],
            t_span=(0.0, t), y0=0.0 * plant.initial_state(),
            settings=PlantSensitivitySettings(corrector=where, rtol=1e-9))
        state, sens = ys[-1], S[-1]
    np.testing.assert_array_equal(state, 0.0)
    assert sens[0, 0] == pytest.approx((np.exp(r * t) - 1.0) / r, rel=1e-6)
    np.testing.assert_array_equal(sens[:, 1], 0.0)
