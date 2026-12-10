"""Properties of randomly generated small plants: mass balance and steady state.

Each plant is an ASM1 mixer taking the influent and a recycle, one to three
CSTRs in series, each aerated or anoxic with its own volume and temperature,
and a ratio splitter returning a random share of the flow to the mixer
(:func:`random_plant`). The benchmark plants test these properties on their own
layouts; here the layout is drawn at random, so a term that only some wiring
exercises (a recycle, an anoxic tank's N2, aeration at another temperature) is
checked on layouts nobody wrote by hand. One plant runs in the fast tier, more
under ``slow``: each is its own compile.

**Mass balance.** ``plant.mass_balance`` closes COD and N over a solved window: what flowed in,
minus what flowed out, left as gas, or accumulated in the units. The benchmark
plants test it on their own layouts; here the layout is drawn at random, so a
term that only some wiring exercises (a recycle, an anoxic tank's N2, aeration
at another temperature) is checked on layouts nobody wrote by hand.

The plant is solved for a day from its default state, so the window starts with a
fast transient and the accumulation term matters.

The balance integrates its fluxes over the saved times with the trapezoidal
rule, so its closure has an integration error that falls with the square of
the save interval. The saved times are log-spaced, dense where the transient
is fast. Two checks follow:

- on that grid the imbalance is below ``CLOSURE`` (measured 3e-4 to 7e-4 on
  such plants);
- on every ``COARSEN``-th saved time it is several times larger (measured 3.9
  to 4.1 times, as the trapezoidal error predicts). An error of the
  integration shrinks as the grid is refined; a missing or double-counted term
  does not, so this tells the two apart without trusting a tolerance alone.

**Steady state.** ``plant.steady_state`` (the algebraic solve) must equal the
end of a long dynamic solve (``SETTLE`` days), state by state, within
``STEADY_RTOL`` of each value plus ``STEADY_ATOL`` of the largest. The absolute
part is for biomass that washes out at a short retention time: the dynamic
solve takes it to ~1e-20, the steady solve stops at ~1e-6, within its own
tolerance. Measured on twelve plants, the real concentrations agree to 3e-8.
"""

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import CSTRUnit, MixerUnit, Plant
from aquakin.plant.cstr import Aeration
from aquakin.plant.mixer import RatioSplitter

#: Saved times over the one-day window: 0, then log-spaced from 1e-4 d.
SAVED = jnp.concatenate([jnp.zeros(1), jnp.logspace(-4.0, 0.0, 96)])
#: The coarse grid keeps every COARSEN-th of them.
COARSEN = 2
#: Relative imbalance allowed on the fine grid: about three times the largest
#: measured, which is the trapezoidal error of the flux integrals.
CLOSURE = 2e-3
#: The coarse imbalance must be at least this many times the fine one (the
#: trapezoidal error predicts COARSEN**2 = 4; measured 3.9 to 4.1).
CONVERGENCE = 2.5
#: Below this the fine imbalance is at the solve's own tolerance, and the ratio
#: is meaningless.
FLOOR = 5e-5
COMPONENTS = ("COD", "N")


def random_plant(model, rng):
    """A random ASM1 flowsheet: mixer, 1-3 CSTRs in series, recycle splitter."""
    n_tanks = int(rng.integers(1, 4))
    recycle = float(rng.uniform(0.2, 0.8))
    plant = Plant(f"random_{n_tanks}_tanks", time_unit="d")
    plant.add_unit(MixerUnit(name="head", input_port_names=["fresh", "recycle"], model=model))
    upstream = "head.out"
    for k in range(n_tanks):
        aerated = rng.random() < 0.6
        plant.add_unit(
            CSTRUnit(
                name=f"tank{k}",
                model=model,
                volume=float(rng.uniform(500.0, 3000.0)),
                input_port_names=["inlet"],
                conditions={"T": float(rng.uniform(283.0, 298.0))},
                aeration=Aeration(kla=float(rng.uniform(80.0, 300.0)), do_sat=8.0)
                if aerated
                else None,
            )
        )
        plant.connect(upstream, f"tank{k}.inlet")
        upstream = f"tank{k}.out"
    ratios = {"recycle": recycle, "effluent": 1.0 - recycle}
    plant.add_unit(RatioSplitter(name="split", model=model, output_port_ratios=ratios))
    plant.connect(upstream, "split.in")
    plant.connect("split.recycle", "head.recycle")
    feed = {
        "SS": rng.uniform(50.0, 300.0),
        "XS": rng.uniform(50.0, 300.0),
        "XI": rng.uniform(10.0, 60.0),
        "SNH": rng.uniform(10.0, 50.0),
        "SNO": rng.uniform(0.0, 5.0),
        "SALK": 7.0,
        "SO": 0.0,
    }
    influent = model.influent(
        {s: float(v) for s, v in feed.items()}, Q=float(rng.uniform(1e3, 2e4))
    )
    plant.add_influent("feed", influent, to="head.fresh")
    return plant


def check_closes(model, seed):
    plant = random_plant(model, np.random.default_rng(seed))
    sol = plant.solve(t_span=(0.0, 1.0), t_eval=SAVED)
    coarse = dataclasses.replace(sol, t=sol.t[::COARSEN], state=sol.state[::COARSEN])
    fine_mb = plant.mass_balance(sol, components=COMPONENTS)
    coarse_mb = plant.mass_balance(coarse, components=COMPONENTS)
    for q in COMPONENTS:
        fine = abs(fine_mb[q].relative_imbalance)
        rough = abs(coarse_mb[q].relative_imbalance)
        where = f"{plant.name} (seed {seed}) {q}"
        assert fine < CLOSURE, f"{where}: imbalance {fine:.2e}"
        assert fine < FLOOR or rough >= CONVERGENCE * fine, (
            f"{where}: imbalance {fine:.2e} on the fine grid, {rough:.2e} on the coarse: "
            "it does not shrink with the save interval, so a term is missing or counted twice"
        )


def test_the_balance_closes_on_a_random_plant(asm1):
    """One random plant in the fast tier (about 12 s, most of it compiling the
    plant's solve, which no cache shares between layouts); more under slow."""
    check_closes(asm1, seed=0)


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(1, 9))
def test_the_balance_closes_on_more_random_plants(asm1, seed):
    check_closes(asm1, seed)


#: Days of dynamic solve taken as settled (each plant's slowest time constant
#: is its retention time, a day or less).
SETTLE = 300.0
#: Allowed difference between the steady and the settled state: relative to
#: each value, plus a floor relative to the largest (washed-out biomass).
STEADY_RTOL = 1e-6
STEADY_ATOL = 1e-7


def check_steady_state(model, seed):
    plant = random_plant(model, np.random.default_rng(seed))
    steady = plant.steady_state()
    assert steady.converged, f"{plant.name} (seed {seed}): the steady solve did not converge"
    final = plant.solve(t_span=(0.0, SETTLE), t_eval=jnp.asarray([SETTLE])).state[-1]
    at_steady, settled = plant.named_state(steady.state), plant.named_state(final)
    pairs = [
        (f"{u}.{s}", at_steady[u][s], v) for u, states in settled.items() for s, v in states.items()
    ]
    largest = max(abs(v) for _, _, v in pairs)
    off = [
        f"{name}: {a!r} at steady state, {b!r} after {SETTLE:g} days"
        for name, a, b in pairs
        if abs(a - b) > STEADY_RTOL * abs(b) + STEADY_ATOL * largest
    ]
    assert off == [], f"{plant.name} (seed {seed}): " + "; ".join(off[:5])


def test_the_steady_state_is_where_the_dynamics_settle(asm1):
    """One random plant in the fast tier (about 12 s: compiling the steady and
    the dynamic solve for a layout no other test shares)."""
    check_steady_state(asm1, seed=1)


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(2, 10))
def test_the_steady_state_is_where_more_random_plants_settle(asm1, seed):
    check_steady_state(asm1, seed)
