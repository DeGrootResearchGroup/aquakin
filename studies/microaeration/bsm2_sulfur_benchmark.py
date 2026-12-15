"""Sulfur benchmark for the micro-aeration model: the BSM2 digester fed sulfate.

Flores-Alsina et al. (2016, Water Res. 95, 370-382, Sec. 3.3 and Fig. 1b) feed
the BSM2 anaerobic digester sulfate at 0.0025 kgS/kgCOD (about 110 gS/m3, as
Na2SO4) with no organic sulfur and report, at steady state and pH 6.9:

- 68% of the sulfur leaves as H2S in the biogas (3865 ppm),
- 21% as dissolved sulfide (23 gS/m3),
- 11% as unreduced sulfate.

This script runs ``adm1_microaeration.yaml`` as that CSTR (the BSM2 feed, 35 C,
19 d retention, no air) to steady state and prints the same split, twice: with
the model's own reducer kinetics (Ahmed & Rodriguez 2018) and with the values of
Flores-Alsina et al. (SI Table 3.3). Their model differs in ways this one does
not reproduce (an ASM2d-derived feed, phosphorus, ion pairing and mineral
precipitation), so agreement is expected in kind, not to the percent. A third
run leaves the acetotrophic reducers out, as their variant A2,1 does: they
report that adding them changes nothing at this sulfur load, but here the
acetotrophs outcompete the hydrogenotrophs whenever both are seeded.

Run from the repository root: ``python studies/microaeration/bsm2_sulfur_benchmark.py``.
"""

import sys
from pathlib import Path

import diffrax
import jax.numpy as jnp
import numpy as np

import aquakin

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tests.validation.bsm2_digester_reference import (  # noqa: E402 - needs ROOT on sys.path
    INFLUENT,
    Q_FEED,
    REFERENCE_SS,
    V_LIQ,
    state_vector,
)

S_TO_COD = 0.0025  # kgS/kgCOD in the feed (Flores-Alsina et al. 2016, Sec. 3.3)
M_S = 32.06  # kg/kmol
GAS = ("S_gas_h2", "S_gas_ch4", "S_gas_co2", "S_gas_h2s", "S_gas_o2", "S_gas_n2")
COD_STATES = (
    "S_su",
    "S_aa",
    "S_fa",
    "S_va",
    "S_bu",
    "S_pro",
    "S_ac",
    "S_h2",
    "S_ch4",
    "S_I",
    "X_c",
    "X_ch",
    "X_pr",
    "X_li",
    "X_I",
)

# Flores-Alsina et al. 2016, SI Tables 1.3 and 3.3. Inhibition constants are
# kgCOD/m3 of free H2S there (64 kgCOD/kmolS), halved here to kgS/m3; the
# sulfate half-saturation is kmol/m3 there (one value per reducer, the
# hydrogenotrophs' used for the one shared here).
FLORES_ALSINA = {
    "k_m_srb_h2": 41.125,
    "K_S_srb_h2": 5.96e-6,
    "Y_srb_h2": 0.05,
    "k_m_srb_ac": 10.0,
    "K_S_srb_ac": 0.176,
    "Y_srb_ac": 0.05,
    "K_SO4": 1.04e-4 * M_S,
    "K_I_h2s_ac": 0.460 / 2,
    "K_I_h2s_c4": 0.481 / 2,
    "K_I_h2s_h2": 0.400 / 2,
    "K_I_h2s_pro": 0.481 / 2,
    "K_I_h2s_srb_ac": 0.499 / 2,
    "K_I_h2s_srb_h2": 0.499 / 2,
}


def feed(model):
    """The BSM2 digester feed with sulfate at ``S_TO_COD``, balanced by sodium."""
    u = state_vector(model, INFLUENT)
    cod = sum(u[model.species_index[n]] for n in COD_STATES)
    so4 = S_TO_COD * cod
    u[model.species_index["S_SO4"]] = so4
    u[model.species_index["S_cat"]] += 2.0 * so4 / M_S  # Na+ from Na2SO4
    return u


def steady_state(model, params, u):
    """Integrate the CSTR for 1500 days (about 80 retention times), from the
    BSM2 steady state with both reducer populations seeded at 0.01 kgCOD/m3."""
    cond = model.default_conditions().fields
    liquid = jnp.array([0.0 if n in GAS else 1.0 for n in model.species])
    D = Q_FEED / V_LIQ
    uj = jnp.asarray(u)

    def rhs(t, C, args):
        return model.dCdt(C, params, cond, 0) + D * (uj - C) * liquid

    C0 = state_vector(model, REFERENCE_SS)
    C0[model.species_index["X_srb_ac"]] = 0.01  # seed the reducers so they can grow
    C0[model.species_index["X_srb_h2"]] = 0.01
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(rhs),
        diffrax.Kvaerno5(),
        t0=0.0,
        t1=1500.0,
        dt0=None,
        y0=jnp.asarray(C0),
        stepsize_controller=diffrax.PIDController(rtol=1e-8, atol=1e-10),
        max_steps=500_000,
        saveat=diffrax.SaveAt(t1=True),
    )
    C = sol.ys[-1]
    residual = float(jnp.max(jnp.abs(rhs(0.0, C, None)) / (jnp.abs(C) + 1e-6)))
    return C, residual


def report(label, model, params, u):
    """Print the steady-state sulfur split and the biogas H2S."""
    C, residual = steady_state(model, params, u)
    cond = model.default_conditions().fields
    ix, pi = model.species_index, model.param_index
    p = {k: float(params[i]) for k, i in pi.items()}
    r = np.asarray(model.rates(C, params, cond, 0))
    rate = dict(zip(model.reaction_names, r, strict=True))
    s_in = Q_FEED * u[ix["S_SO4"]]
    out = {
        "biogas H2S": rate["gas_outflow_h2s"] * p["V_gas"],
        "dissolved sulfide": Q_FEED * float(C[ix["S_IS"]]),
        "sulfate": Q_FEED * float(C[ix["S_SO4"]]),
        "elemental sulfur": Q_FEED * float(C[ix["X_S0"]]),
    }
    RT = p["R_T"]
    partial = {
        "h2": RT / 16 * C[ix["S_gas_h2"]],
        "ch4": RT / 64 * C[ix["S_gas_ch4"]],
        "co2": RT * C[ix["S_gas_co2"]],
        "h2s": RT / M_S * C[ix["S_gas_h2s"]],
    }
    dry = float(sum(partial.values()))
    pH = float(model.derived_condition_fn(C, params, cond, 0)["pH"])
    print(f"\n{label}  (steady-state residual {residual:.1e})")
    print(f"  sulfur in {s_in:.2f} kgS/d, out {sum(out.values()):.2f} kgS/d")
    for k, v in out.items():
        print(f"  {k:18s} {v:6.2f} kgS/d  {100 * v / s_in:5.1f}%")
    print(
        f"  dissolved sulfide {1000 * float(C[ix['S_IS']]):.1f} gS/m3, "
        f"sulfate {1000 * float(C[ix['S_SO4']]):.1f} gS/m3, pH {pH:.2f}"
    )
    print(
        f"  biogas H2S {1e6 * float(partial['h2s']) / dry:.0f} ppm (dry), "
        f"CH4 {100 * float(partial['ch4']) / dry:.1f}%"
    )
    print(
        f"  reducers: X_srb_h2 {1000 * float(C[ix['X_srb_h2']]):.1f}, "
        f"X_srb_ac {1000 * float(C[ix['X_srb_ac']]):.1f} gCOD/m3"
    )


def main():
    model = aquakin.load_model_from_file(ROOT / "studies/microaeration/adm1_microaeration.yaml")
    base = model.default_parameters().at[model.param_index["s_aa"]].set(0.0)
    u = feed(model)
    print(
        "Flores-Alsina et al. 2016: biogas 68% (3865 ppm), dissolved 21% (23 gS/m3), "
        "sulfate 11%, pH 6.9"
    )
    report("This model, default kinetics", model, base, u)
    fa = base
    for name, value in FLORES_ALSINA.items():
        fa = fa.at[model.param_index[name]].set(value)
    report("This model, Flores-Alsina kinetics", model, fa, u)
    # Their variant A2,1: hydrogenotrophic reducers only. The acetotrophs are
    # removed by their uptake rate, not by a zero seed: round-off leaves a
    # trace of them that grows over the 1500 days whenever they can.
    h2_only = fa.at[model.param_index["k_m_srb_ac"]].set(0.0)
    report("This model, Flores-Alsina kinetics, hydrogenotrophs only", model, h2_only, u)


if __name__ == "__main__":
    main()
