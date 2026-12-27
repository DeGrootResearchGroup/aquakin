"""BSM2 hydraulic influent bypass under wet-weather flow.

Builds the BSM2 plant with the influent bypass enabled
(``build_bsm2(bypass=InfluentBypass())``) and drives it with a one-day storm
well above the bypass threshold. Raw influent flow above the threshold is diverted
around the whole treatment train and rejoined with the clarified effluent, so the
flow through the plant is held at the threshold at the cost of releasing
untreated wastewater -- the classic wet-weather trade-off.

The threshold is about three times the plant's average flow, which the secondary
clarifier holds for a day but not for long: if this storm went on, the sludge
blanket would reach the overflow within two to three days and the treated stream would
lose its solids too.

The script reports the flow split and contrasts the clarified (treated) stream
with the final (treated + bypassed) effluent, showing the pollutant load the
bypass adds.
"""

import jax.numpy as jnp

import aquakin
from aquakin.plant.bsm import (
    InfluentBypass,
    bsm2_asm1_model,
    bsm2_constant_influent,
    bsm2_parameters,
    bsm2_warm_start,
    build_bsm2,
    evaluate_bsm2,
)
from aquakin.plant.bsm.bsm2 import BSM2_BYPASS_Q
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.metrics import derived_COD, derived_TSS


def main() -> None:
    asm1 = bsm2_asm1_model()
    adm1 = aquakin.load_model("adm1")
    params = bsm2_parameters(asm1, adm1)

    # A one-day storm at 1.5x the bypass threshold.
    Q_storm = 1.5 * BSM2_BYPASS_Q
    C = bsm2_constant_influent(asm1).C[0]
    influent = InfluentSeries(t=jnp.array([0.0, 1e4]), Q=jnp.full((2,), Q_storm),
                              C=jnp.tile(C, (2, 1)), model=asm1)

    plant = build_bsm2(asm1, adm1, bypass=InfluentBypass())
    plant.add_influent("feed", influent)

    y0 = bsm2_warm_start(plant)

    print(f"Driving BSM2 (influent bypass on) at a storm flow "
          f"{Q_storm:.0f} m³/d (threshold {BSM2_BYPASS_Q:.0f}) ...")
    sol = plant.solve(t_span=(0.0, 1.0), t_eval=jnp.linspace(0.0, 1.0, 25),
                      params=params, y0=jnp.asarray(y0),
                      rtol=1e-5, atol=1e-3,
                      integrator=aquakin.IntegratorConfig(max_steps=500_000))

    bp = plant.stream(sol, "bypass_split.bypass", params)
    pl = plant.stream(sol, "bypass_split.to_plant", params)
    treated = plant.stream(sol, "settler.overflow", params)
    eff = plant.stream(sol, plant.effluent_endpoint, params)

    print()
    print(f"Flow split (m³/d): bypassed = {float(bp.Q[-1]):8.0f}   "
          f"to plant = {float(pl.Q[-1]):8.0f}")
    print()
    print("At the end of the storm:")
    print(f"{'stream':<22}{'Q (m³/d)':>12}{'COD (g/m³)':>14}{'TSS (g/m³)':>14}")
    print("-" * 62)
    for label, s in (("clarified (treated)", treated), ("final effluent", eff)):
        cod = float(derived_COD(s.C[-1], asm1))
        tss = float(derived_TSS(s.C[-1], asm1))
        print(f"{label:<22}{float(s.Q[-1]):>12.0f}{cod:>14.1f}{tss:>14.1f}")

    ev = evaluate_bsm2(plant, sol, params)
    print()
    print(f"EQI (final effluent) = {ev.eqi:.0f} kg/d  "
          f"over the day, most of it from the untreated bypass.")


if __name__ == "__main__":
    main()
