"""BSM1 dry-weather demo.

Builds the canonical BSM1 reference plant (5 ASM1 reactors + secondary
clarifier, internal + RAS recycles), settles it under the average load, drives
it with the benchmark's 14-day dry-weather influent, and evaluates the last
seven days, as the benchmark does. End-to-end demonstration of the
``aquakin.plant`` sub-package.
"""

import jax.numpy as jnp

import aquakin
from aquakin import evaluate_bsm1
from aquakin.plant.bsm import build_bsm1, load_bsm1_influent
from aquakin.plant.bsm.bsm1 import BSM1_Q_AVG

# The BSM1 average dry-weather load, which the plant is settled under.
AVERAGE_FEED = {"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,
                "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}


def main() -> None:
    model = aquakin.load_model("asm1")

    plant = build_bsm1(model=model)
    inf = load_bsm1_influent("dry", model)
    plant.add_influent("feed", inf, to="inlet_mix.fresh")

    print("BSM1 plant:")
    print(f"  units: {list(plant.units.keys())}")
    print(f"  state size: {sum(u.state_size for u in plant.units.values())}")
    print(f"  influent: dry weather, {inf.t.shape[0]} samples over "
          f"{float(inf.t[-1]):.1f} days, avg Q = {float(inf.Q.mean()):.0f} m³/d")
    print()

    settled = build_bsm1(model=model)
    settled.add_influent("feed", model.influent(AVERAGE_FEED, Q=BSM1_Q_AVG),
                         to="inlet_mix.fresh")
    steady = settled.steady_state()

    print("Solving the 14-day record from the steady state "
          "(open-loop kLa, Takács clarifier) ...")
    # The averages below are over the times saved: days 7 to 14, every 15 min as
    # the influent is given, so that a daily cycle is averaged and not sampled.
    sol = plant.solve(
        t_span=(0.0, 14.0),
        t_eval=jnp.linspace(7.0, 14.0, 7 * 96 + 1),
        y0=steady.state, rtol=1e-5, atol=1e-3,
        integrator=aquakin.IntegratorConfig(max_steps=300_000),
    )

    print()
    print("Tank-5 effluent state at simulation end:")
    # final_named reads the last-point values for several species in one call
    # (no per-species [-1] slice). Units come from the model (carried through
    # compile), not a hand-kept name->unit table -- no risk of mislabelling N as COD.
    finals = sol.final_named("tank5", ("SS", "SNH", "SNO", "SO", "XB_H", "XB_A"))
    for sp, val in finals.items():
        print(f"  {sp:5s} = {val:7.2f}  {model.units_of(sp)}")

    print()
    print("Per-tank XB_H (heterotrophic biomass) at simulation end:")
    for name in ("tank1", "tank2", "tank3", "tank4", "tank5"):
        val = float(sol.C_named(name, "XB_H")[-1])
        print(f"  {name}: {val:7.1f}  {model.units_of('XB_H')}")

    # Headline BSM1 performance indices (EQI / OCI). The evaluation prints a
    # labeled, units-annotated breakdown -- each OCI term with its value, units
    # and signed contribution to the index, plus the OCI-definition caveat -- so
    # the headline numbers aren't bare floats to misread against published values.
    ev = evaluate_bsm1(plant, sol)
    print()
    print(ev.report())          # == print(ev); fields (ev.eqi, ev.oci, ...) too


if __name__ == "__main__":
    main()
