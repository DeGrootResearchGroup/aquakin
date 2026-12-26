"""Combined biological + chemical phosphorus removal (ASM2d A²O plant).

On a VFA-limited influent the biological P removal alone cannot meet an
effluent-phosphorus permit. Dosing a ferric salt into the aerobic zone
precipitates the residual phosphate as metal phosphate (the ASM2d
``XMeOH``/``XMeP`` precipitation), polishing the effluent -- the standard
combined bio-P + chemical-P strategy. This sweeps the ferric dose and shows the
effluent phosphorus falling to the permit limit.

The permit is on total phosphorus, which the effluent's solids carry too: about
1 g P/m3 of it here, in biomass and metal phosphate, that no dose removes. A
limit near that needs a filter. The dose also adds solids to the clarifier.

Run:
    python examples/chemical_p_removal.py
"""

import jax.numpy as jnp

import aquakin
from aquakin.plant import EvaluationSettings, FerricDose, a2o_influent, a2o_warm_start, build_a2o

PERMIT_TP = 2.0  # g P / m³ effluent target, total phosphorus


def steady_effluent(ferric):
    net = aquakin.load_model("asm2d")
    # A VFA-limited influent: biological P removal alone leaves residual
    # phosphate above the permit.
    influent = a2o_influent(net, overrides={"SA": 20.0})
    plant = build_a2o(net, ferric=ferric)
    plant.add_influent("feed", influent)
    y0 = a2o_warm_start(plant)
    sol = plant.solve(t_span=(0.0, 200.0), t_eval=jnp.array([200.0]), y0=y0,
                      forward_fast=True, rtol=1e-5, atol=1e-3,
                      integrator=aquakin.IntegratorConfig(max_steps=8_000_000))
    effluent = plant.evaluate(sol, settings=EvaluationSettings(channels=("SPO4", "TP", "TSS"))).effluent
    return tuple(effluent[c]["mean"] for c in ("SPO4", "TP", "TSS"))


def main():
    print("Combined bio-P + chemical-P removal (VFA-limited influent)")
    print(f"  effluent permit: {PERMIT_TP:.1f} g P/m3, total phosphorus\n")
    print(f"  {'ferric dose (m3/d)':>20s} | {'effluent SPO4':>14s} | {'effluent TP':>12s} | {'TSS':>6s} | permit")
    print("  " + "-" * 71)
    for ferric in [None, FerricDose(flow=2.0), FerricDose(flow=4.0),
                   FerricDose(flow=6.0)]:
        spo4, tp, tss = steady_effluent(ferric)
        dose = 0.0 if ferric is None else ferric.flow
        ok = "PASS" if tp <= PERMIT_TP else "fail"
        tag = "  (bio-P only)" if ferric is None else ""
        print(f"  {dose:20.1f} | {spo4:11.2f}    | {tp:9.2f}    | {tss:6.1f} | {ok}{tag}")
    print("\nBiological P removal alone leaves residual phosphate above the permit;"
          "\nferric dosing precipitates it as metal phosphate to meet the limit.")


if __name__ == "__main__":
    main()
