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


@pytest.fixture(scope="module")
def asm1():
    return aquakin.load_model("asm1")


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
    {"forward_fast": True},
], ids=["default", "order 5", "coloured", "persistent", "forward_fast"])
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
    the state does not make it zero: more nitrifiers, less ammonia. Both adjoints
    and the forward mode agree."""
    plant, y0, i, _ = _tank(asm1)
    ammonia = asm1.species_index["SNH"]

    def outcome(seed, **options):
        return plant.solve((0.0, 8.0), y0=y0.at[i].set(seed), rtol=1e-8,
                           params=plant.default_parameters(), **options).state[-1, ammonia]

    reverse = float(jax.grad(outcome)(0.0))
    through = aquakin.DifferentiationConfig(mode="forward", method="through_solve")
    forward = float(jax.jacfwd(lambda s: outcome(s, diff=through))(0.0))
    assert reverse < -1.0
    assert forward == pytest.approx(reverse, rel=1e-5)
