"""The plant-wide bio-P level (``plantwide_bio_p``) at two full-scale plants: the
inputs, their ranges, the papers' constants and the acceptance rules.

Hardenberg (Meijer, van Loosdrecht & Heijnen 2001) and Holten (van Veldhuizen,
van Loosdrecht & Heijnen 1999), on the plant layouts, targets and bands that
judge ``asm2d_tud`` there (``hardenberg_plant``, ``hardenberg_targets``,
``holten_plant``, ``holten_targets``). Everything in this module was committed
before the level was first run on either plant (issue #1824, step 2). The inputs,
ranges, constants and rules do not change after: a later idea is recorded as post
hoc and does not move a verdict. How the runs are solved did change, before any
result was read: the steady-state solver alone does not converge from these
starts, so each plant is first run forward (``steady``).

**Inputs.** Each input a paper does not give has a main value and a range,
varied one at a time (``HARDENBERG_CASES``, ``HOLTEN_CASES``):

- *pH.* Holten: "about 6.9 everywhere" (p. 3462), 6.8 to 7.0. Hardenberg: not
  measured in either publication; 7.0, where Meijer's (2004, Table 5) phosphate
  yield 0.184 pH - 0.94 gives the 0.35 it lists; 6.8 to 7.5.
- *Propionate share of the influent VFA.* Hardenberg, Table 2 (g COD/m3): acetic
  68.3, propionic 12.3, butyric 5.4, valeric 5.2. The level has two VFA:
  propionic plus half the valeric is propionate (valerate oxidizes to one
  acetyl and one propionyl unit), the rest acetate: 0.16; 0.13 (propionic
  alone) to 0.19 (all the valeric). Holten: "almost entirely of acetate"
  (p. 3461): 0, to 0.10.
- *Temperature.* Hardenberg 17.6 C, 17 to 20; Holten 12 C, 10 to 14 (as
  ``hardenberg_plant`` and ``holten_plant``).
- *Organic P content* of SF, XI and XS: Hardenberg 0.0038 g P/g COD, which makes
  the measured total P (``hardenberg_targets.ORGANIC_P_CONTENT``), and the
  level's own 0.01; Holten the level's own 0.01, and 0.0038.

**Other assumptions.** Alkalinity is inorganic carbon at 12 g C/mol. The aerated
tanks strip the level's dissolved gases. The level has no TSS state, so Holten's
mixed liquor is the particulates weighed by ``asm2d_tud``'s TSS factors
(``TSS_FACTORS``).

**Acceptance rules** (owner, 2026-12-24), for the level's own constants
(``defaults``):

1. Bands: Hardenberg, the measured average plus or minus one standard deviation;
   Holten, the larger of 20 % and 0.5 g/m3, plus the reading error. A band that
   reaches zero is reported, not counted. 9 and 7 are counted.
2. A quantity *passes* if it is inside its band in the main case and at every
   range end, *misses* if outside in all of them, and otherwise *depends on the
   input*, which never counts as a pass (``classify``).
3. The main case must converge, be stable against GAOs (``is_stable``: seeded at
   1 g COD/m3 of each group, 150 days) and close its COD, N and P balances
   (``BALANCE_TOLERANCE``). It is solved from every start in ``STARTS``; where
   they end differently (``distinct``), every state counts under rule 2, and
   every range end is solved from each of them.
4. A plant is *described* if at least two thirds of its counted quantities pass
   (6 of 9, 5 of 7), among them the nitrate one (``NITRATE``), and both
   phosphorus conditions hold under rule 2: the anaerobic phosphate is inside
   its band (``ANAEROBIC_P``), and the final phosphate is not above
   ``FINAL_P_MAX`` (one-sided, since its band reaches zero; not counted among
   the 9 and 7).
5. A run whose solver fails or does not converge is *not run*, with its error:
   neither a pass nor a miss. The main case is run if at least one start
   converges; a verdict that lacks a range end or a start says which.

The papers' own constants (``PUBLISHED``, ``published_values``) are a second,
separate run. The authors calibrated some of them on these data, so it is
reported and never counts towards a verdict.
"""

from __future__ import annotations

import math
import shutil
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

import aquakin
from tests.validation import hardenberg_plant as hardenberg
from tests.validation import holten_plant as holten
from tests.validation.hardenberg_targets import (
    ORGANIC_P_CONTENT,
    TABLE_3,
    informative,
    measured_band,
)
from tests.validation.holten_targets import VARIABLES, ZONES, band
from tests.validation.plant_steady import ImplicitEuler, with_values

MODELS = Path(__file__).parents[2] / "examples" / "plantwide" / "models"
OWN_ORGANIC_P = 0.01  # g P/g COD of SF, XI and XS in plantwide_bio_p (ASM2d's)
CARBON = 12.0  # g C per mol of alkalinity
#: The first waste flow tried (m3/d), asm2d_tud's.
WASTE = {"Hardenberg": 219.0, "Holten": 70.0}


@dataclass(frozen=True)
class Case:
    """The inputs of one run."""

    ph: float
    propionate_share: float
    temperature_c: float
    organic_p: float


HARDENBERG_MAIN = Case(ph=7.0, propionate_share=0.16, temperature_c=17.6, organic_p=ORGANIC_P_CONTENT)
HOLTEN_MAIN = Case(ph=6.9, propionate_share=0.0, temperature_c=12.0, organic_p=OWN_ORGANIC_P)
HARDENBERG_CASES = {
    "main": HARDENBERG_MAIN,
    "pH 6.8": replace(HARDENBERG_MAIN, ph=6.8),
    "pH 7.5": replace(HARDENBERG_MAIN, ph=7.5),
    "propionate 0.13": replace(HARDENBERG_MAIN, propionate_share=0.13),
    "propionate 0.19": replace(HARDENBERG_MAIN, propionate_share=0.19),
    "17 C": replace(HARDENBERG_MAIN, temperature_c=17.0),
    "20 C": replace(HARDENBERG_MAIN, temperature_c=20.0),
    "own organic P": replace(HARDENBERG_MAIN, organic_p=OWN_ORGANIC_P),
}
HOLTEN_CASES = {
    "main": HOLTEN_MAIN,
    "pH 6.8": replace(HOLTEN_MAIN, ph=6.8),
    "pH 7.0": replace(HOLTEN_MAIN, ph=7.0),
    "propionate 0.10": replace(HOLTEN_MAIN, propionate_share=0.10),
    "10 C": replace(HOLTEN_MAIN, temperature_c=10.0),
    "14 C": replace(HOLTEN_MAIN, temperature_c=14.0),
    "low organic P": replace(HOLTEN_MAIN, organic_p=ORGANIC_P_CONTENT),
}

#: The mixed liquor every reactor starts from (g COD/m3; XPP g P/m3), at the
#: solids both plants hold, with 50 g COD/m3 of each GAO group.
MIXED_LIQUOR = {
    "SO2": 0.5, "SF": 1.0, "SA": 0.5, "SI": 40.0, "SNH4": 5.0, "SNO3": 3.0, "SN2": 15.0, "SPO4": 5.0, "SIC": 80.0,
    "XI": 1800.0, "XS": 100.0, "XH": 1500.0, "XAUT": 120.0,
    "XPAO": 700.0, "XPP": 100.0, "XGLY_PAO": 120.0, "XPHA_PAO_AC": 20.0,
    "XGAOC": 50.0, "XGLY_GAOC": 10.0, "XGAOA": 50.0, "XGLY_GAOA": 10.0,
}  # fmt: skip
_NO_NITRIFIERS = {"XAUT": 0.1, "SNH4": 40.0, "SNO3": 0.0}
#: The starts of the main case (rule 3): what each changes in ``MIXED_LIQUOR``.
STARTS = {
    "nitrifying": {},
    "not nitrifying": _NO_NITRIFIERS,
    "nitrifying, almost no GAOs": {"XGAOC": 1e-3, "XGLY_GAOC": 2e-4, "XGAOA": 1e-3, "XGLY_GAOA": 2e-4},
    "nitrifying, GAO-rich": {
        "XPAO": 50.0, "XPP": 7.0, "XGLY_PAO": 8.0, "XPHA_PAO_AC": 1.0,
        "XGAOC": 350.0, "XGLY_GAOC": 70.0, "XGAOA": 350.0, "XGLY_GAOA": 70.0,
    },
}  # fmt: skip

#: asm2d_tud's suspended-solids factors (g TSS per g COD; per g P for XPP).
TSS_FACTORS = {"XI": 0.75, "XS": 0.75, "XPP": 3.23, "biomass": 0.90, "PHA": 0.60, "GLY": 0.84}


def model_with_organic_p(content, folder):
    """``plantwide_bio_p`` whose SF, XI and XS hold ``content`` g P/g COD: the
    level itself at its own 0.01, otherwise a variant file in ``folder``."""
    if content == OWN_ORGANIC_P:
        return aquakin.load_model_from_file(MODELS / "plantwide_bio_p.yaml")
    folder = Path(folder)
    for name in ("plantwide_core.yaml", "plantwide_bio_p.yaml"):
        shutil.copy(MODELS / name, folder)
    species = "\n".join(f"  - {{name: {s}, composition: {{P: {content!r}}}}}" for s in ("SF", "XI", "XS"))
    path = folder / "plantwide_bio_p_organic_p.yaml"
    path.write_text(
        "model: {name: plantwide_bio_p, extends: plantwide_bio_p.yaml}\nspecies:\n" + species + "\n"
    )
    return aquakin.load_model_from_file(path)


def _with_vfa(values, share):
    """``values`` with its ``SA`` split into acetate and a ``share`` of propionate."""
    vfa = values.pop("SA")
    return {**values, "SA": (1.0 - share) * vfa, "SPRO": share * vfa}


def hardenberg_feeds(case):
    """Table 2's model influent and thickener overflow in the level's species."""
    given = hardenberg.INFLUENT
    influent = _with_vfa(
        {
            "SF": given["SF"], "SA": given["SA"], "SI": given["SI"], "XI": given["XI"], "XS": given["XS"],
            "SNH4": given["SNH"], "SNO3": given["SNO"], "SPO4": given["SPO"],
            "SIC": CARBON * 1000.0 * given["SHCO"],
            "XAUT": 0.01, "XH": 0.01, "XPAO": 0.01, "XPP": 0.001, "XPHA_PAO_AC": 0.001, "XGLY_PAO": 0.001,
        },
        case.propionate_share,
    )  # fmt: skip
    given = hardenberg.THICKENER
    thickener = {"SNH4": given["SNH"], "SPO4": given["SPO"], "SIC": CARBON * 1000.0 * given["SHCO"]}
    return influent, thickener


def holten_feed(model, case):
    """Table 6's COD in the level's species, with the ammonium and phosphate
    that make Table 5's TKN and total P with the organic N and P it carries."""
    cod = _with_vfa(dict(holten.INFLUENT_COD), case.propionate_share)
    contents = model.composition()

    def organic(quantity):
        return sum(float(contents[s].get(quantity, 0.0)) * c for s, c in cod.items())

    return {
        **cod,
        "SNH4": holten.INFLUENT_TKN - organic("N"),
        "SPO4": holten.INFLUENT_TP - organic("P"),
        "SIC": CARBON * 1000.0 * holten.INFLUENT_ALKALINITY,
        "XAUT": 0.01, "XH": 0.01, "XPAO": 0.01, "XPP": 0.001, "XPHA_PAO_AC": 0.001, "XGLY_PAO": 0.001,
    }  # fmt: skip


def particulate_cod(model, C):
    """Particulate COD (g COD/m3): each particulate species at its COD content."""
    contents = model.composition()
    weights = [
        float(contents[s].get("COD", 0.0)) if model.species_phases[s] == "particulate" else 0.0
        for s in model.species
    ]
    return float(np.asarray(C) @ np.array(weights))


def _tss_factor(species):
    """The TSS factor of one of the level's particulate species."""
    if species in TSS_FACTORS:
        return TSS_FACTORS[species]
    for store in ("PHA", "GLY"):
        if species.startswith(f"X{store}_"):
            return TSS_FACTORS[store]
    return TSS_FACTORS["biomass"]


def suspended_solids(model, C):
    """Suspended solids (g TSS/m3): the particulates weighed by ``TSS_FACTORS``."""
    weights = [_tss_factor(s) if model.species_phases[s] == "particulate" else 0.0 for s in model.species]
    return float(np.asarray(C) @ np.array(weights))


# --- The papers' constants -----------------------------------------------------------

#: g COD per C-mol: the level's PAO and GAO biomass, glycogen, and the PAOs'
#: PHA made from acetate (PHB) and from propionate (0.56 PHV and 0.67 PH2MV).
COD_X = 34.76
COD_GLY = 32.0
COD_PHA = {"AC": 36.0, "PR": (0.56 * 38.4 + 0.67 * 40.0) / 1.23}
P_MASS = 31.0
#: The PAO temperature coefficient of van Veldhuizen et al. (1999, p. 3461).
THETA_PAO = math.exp(0.069)


def k_pha(k, origin):
    """1999's ``k_PHA f_PHA^(2/3)`` (g COD/g COD/d) as the level's C-mol/(C-mol h)."""
    return k / 24.0 * (COD_X / COD_PHA[origin]) ** (1.0 / 3.0)


def k_gly(k, origin):
    """1999's ``k_GLY f_PHA^(2/3) / f_GLY`` (g COD/g COD/d) as C-mol/(C-mol h)."""
    return k / 24.0 * (COD_X / COD_GLY) ** 2 * (COD_PHA[origin] / COD_X) ** (2.0 / 3.0)


def k_pp(k):
    """1999's ``k_PP / f_PP`` (g P/g COD/d) as the level's P-mol/(C-mol h)."""
    return k / 24.0 * (COD_X / P_MASS) ** 2


def alpha_intercept(y_po4, ph):
    """The intercept that makes the phosphate released per acetate, ``1/4 +
    0.16 pH + intercept`` P-mol/C-mol, equal ``y_po4`` g P/g COD at ``ph``."""
    return y_po4 * COD_GLY / P_MASS - 0.25 - 0.16 * ph


@dataclass(frozen=True)
class Entry:
    """One constant of the papers and what the run does with it."""

    paper: str
    ours: tuple[str, ...]  # the level's parameters, empty where it has no counterpart
    why: str


#: van Veldhuizen et al. (1999, Tables 2 and 3) and ASM2 (Henze et al. 2000,
#: Table 4.3), with each plant's calibrated values (Meijer et al. 2001, Table 7;
#: step 2, p. 2717). The PAO rate laws are the level's own forms (1999, Table 2:
#: ``f_PHA^(2/3)``, ``f_PHA^(2/3)/f_GLY``, ``1/f_PP``), so the rates carry over
#: with their units; the level also has storage maxima, and a limit on storage to
#: what the PHA oxidized can pay for, that the 1999 forms lack.
PUBLISHED = (
    Entry("q_s,max 9.67", ("q_PAO_HAc", "q_PAO_HPr"), "one VFA there, so both acids, per g COD"),
    Entry("K_PA 4", ("K_VFA_BIOP",), "the GAOs share it here"),
    Entry("K_PNO3 1.4", ("KNO3_PAO",), "PAO nitrate affinity"),
    Entry("K_O2", ("KO2_PAO", "KO2_H"), "0.2; Hardenberg 0.7, for PAOs and heterotrophs, not hydrolysis"),
    Entry("K_PNH4 0.05", ("KNH4_PAO",), "equal already"),
    Entry("k_PHA 7.55", ("k_PHA_PAO_AC", "k_PHA_PAO_PR"), "one PHA there, so both pools"),
    Entry("k_GLY 1.09", ("k_GLY_PAO_AC", "k_GLY_PAO_PR"), "one PHA there, so both pools"),
    Entry("k_PP", ("k_PP_PAO_AC", "k_PP_PAO_PR"), "0.05 at 20 C; Holten 0.07 at 12 C"),
    Entry("eta_PNO3", ("etaNO3_BIOP",), "Hardenberg 0.8, Holten 0.7"),
    Entry("Y_PO4 0.36", ("alpha_PAO_HAc_int",), "phosphate per acetate, at the plant's pH"),
    Entry("theta 0.069 (PAO)", ("theta_PAO_upt", "theta_PAO_ana", "theta_PAO_PHA", "theta_PAO_GLY", "theta_PAO_PP",
                                "theta_PAO_maint"), "the level holds the PAO rates constant above 20 C; both plants are colder"),
    Entry("K_P (nitrifiers)", ("KP_AUT",), "0.01; Hardenberg 0.001"),
    Entry("lysis (ASM2)", ("eta_b_AN", "eta_b_AN_AUT", "eta_b_NOX_AUT"), "no reduction outside aerobic conditions"),
    Entry("m_AN 0.05, m_ATP 0.456", (), "equal already"),
    Entry("mu_H, K_F, K_A, K_h, K_X, eta_fe, eta_NO3, b_H, Y_H, mu_AUT, b_AUT, K_NH4, Y_A", (), "ASM2's, equal already"),
    Entry("K_PPO4 0.01, K_PPPO4 3.1", (), "growth's and poly-P storage's; the level has one, K_PO4_BIOP, shared with the GAOs"),
    Entry("g_PP", (), "a lower oxygen affinity of poly-P storage alone; the level has none"),
    Entry("K_PPHA, K_PGLY, K_PPP 0.01", (), "on concentrations there, on fractions of the biomass here"),
    Entry("q_fe", (), "fermentation without growth there, growth with a yield here"),
    Entry("K_ALK", (), "the level has no alkalinity limits"),
)  # fmt: skip


def published_values(plant, ph):
    """The level's parameters at the papers' constants for ``plant`` ("Hardenberg"
    or "Holten") at ``ph``, at the parameters' 20 C reference."""
    here = {
        "Hardenberg": {"K_O2": 0.7, "eta": 0.8, "K_P": 0.001, "k_PP": 0.05},
        # k_PP 0.07 is a 12 C value (p. 3463: recalculated to 12 C).
        "Holten": {"K_O2": 0.2, "eta": 0.7, "K_P": 0.01, "k_PP": 0.07 * THETA_PAO**8.0},
    }[plant]
    values = {
        "q_PAO_HAc": 9.67, "q_PAO_HPr": 9.67, "K_VFA_BIOP": 4.0, "KNO3_PAO": 1.4,
        "KO2_PAO": here["K_O2"], "KO2_H": here["K_O2"], "KNH4_PAO": 0.05,
        "etaNO3_BIOP": here["eta"], "alpha_PAO_HAc_int": alpha_intercept(0.36, ph),
        "KP_AUT": here["K_P"], "eta_b_AN": 1.0, "eta_b_AN_AUT": 1.0, "eta_b_NOX_AUT": 1.0,
        **{f"theta_PAO_{x}": THETA_PAO for x in ("upt", "ana", "PHA", "GLY", "PP", "maint")},
    }  # fmt: skip
    for origin in ("AC", "PR"):
        values[f"k_PHA_PAO_{origin}"] = k_pha(7.55, origin)
        values[f"k_GLY_PAO_{origin}"] = k_gly(1.09, origin)
        values[f"k_PP_PAO_{origin}"] = k_pp(here["k_PP"])
    return values


# --- The runs ----------------------------------------------------------------------

SEED_GAO = 1.0  # g COD/m3 of each GAO group, with 0.3 of it again as glycogen
STABILITY_DAYS = 150.0
#: How long each plant is run forward before its steady state is solved for
#: (days): long enough that a population washing out is gone.
SETTLE_DAYS = 1e5
GAOS = {"XGAOC": "XGLY_GAOC", "XGAOA": "XGLY_GAOA"}


def build(plant_name, model, case, values=None):
    """The plant of ``case`` and its parameters, the waste flow aside.

    Parameters
    ----------
    plant_name : {"Hardenberg", "Holten"}
        The plant.
    model : CompiledModel
        ``model_with_organic_p(case.organic_p, ...)``.
    case : Case
        The inputs.
    values : dict, optional
        Model constants that replace the level's own (``published_values``).

    Returns
    -------
    plant : Plant
    params : jax.Array
    """
    if plant_name == "Hardenberg":
        influent, thickener = hardenberg_feeds(case)
        plant = hardenberg.hardenberg_plant(
            model,
            WASTE["Hardenberg"],
            hardenberg.Layout(temperature_c=case.temperature_c),
            influent=influent,
            thickener=thickener,
            stripped="model",
            ph=case.ph,
        )
    else:
        plant = holten.holten_plant(
            model,
            None,
            WASTE["Holten"],
            case.temperature_c,
            influent=holten_feed(model, case),
            stripped="model",
            ph=case.ph,
        )
    return plant, with_values(plant, model, values or {}, case.temperature_c)


def start_state(plant, model, start):
    """The plant's state with every tank at the mixed liquor of ``STARTS[start]``."""
    mixed_liquor = model.concentrations({**MIXED_LIQUOR, **STARTS[start]}, base="zero")
    return plant.initial_state(overrides=dict.fromkeys(plant.activated_sludge_reactors(), mixed_liquor))


def at_waste(plant_name, plant, params, q_waste):
    """``params`` at the waste flow ``q_waste`` (m3/d) of a ``steady`` state."""
    module = hardenberg if plant_name == "Hardenberg" else holten
    return module.waste_parameters(plant, params, q_waste)


def steady(plant_name, plant, model, params, y0, run=None):
    """The steady state at the plant's held solids (``plant_steady.Steady``).

    At each waste flow the plant is run forward ``SETTLE_DAYS`` by ``run`` (an
    ``ImplicitEuler``; pass one to reuse its compiled plant), and
    ``plant.steady_state`` then solves and checks the root: its residual, that it
    is isolated, and that it is stable.
    """
    run = ImplicitEuler(plant) if run is None else run

    def settle(p, y):
        return run(p, y, SETTLE_DAYS)

    if plant_name == "Hardenberg":
        return hardenberg.steady_at_controlled_solids(
            plant, model, params, WASTE["Hardenberg"], y0, solids=particulate_cod, settle=settle
        )
    return holten.steady_at_held_mlss(
        plant, model, params, WASTE["Holten"], y0, solids=suspended_solids, settle=settle
    )


def quantities(plant_name, model, streams):
    """The measured quantities of a steady state: ``{(zone, variable): value}``."""
    at = HARDENBERG_STREAMS if plant_name == "Hardenberg" else HOLTEN_STREAMS
    contents = model.composition()
    p = np.array([float(contents[s].get("P", 0.0)) for s in model.species])
    result = {}
    for zone, key in at.items():
        C = np.asarray(streams[key].C)
        species = dict(zip(model.species, C, strict=True))
        result |= {
            (zone, "PO4"): species["SPO4"],
            (zone, "NH4"): species["SNH4"],
            (zone, "NO3"): species["SNO3"],
            (zone, "NOx"): species["SNO3"],
            (zone, "X"): particulate_cod(model, C),
            (zone, "Ptot"): C @ p,
        }
    return {k: float(v) for k, v in result.items()}


def distinct(results):
    """The indices of the ``quantities`` results that differ from every earlier
    one by more than 1 % and 0.01 g/m3 in some quantity."""

    def same(a, b):
        return all(abs(a[k] - b[k]) <= max(0.01, 0.01 * abs(b[k])) for k in b)

    kept = []
    for i, result in enumerate(results):
        if not any(same(result, results[j]) for j in kept):
            kept.append(i)
    return kept


def run_from(plant, params, y0, days, t_eval):
    """The plant run ``days`` from ``y0`` by ``plant.solve``, at the A2O stability
    check's tolerances."""
    return plant.solve(
        t_span=(0.0, days), t_eval=np.asarray(t_eval), y0=y0, params=params, rtol=1e-6, atol=1e-4,
        integrator=aquakin.IntegratorConfig(max_steps=4_000_000),
    )  # fmt: skip


def gao_invasion(plant, model, params, state, run=None):
    """Seed both GAO groups in every tank and run ``STABILITY_DAYS`` (by ``run``,
    an ``ImplicitEuler``, at a relative tolerance of 1e-3 when None).

    Returns
    -------
    dict
        ``{group: (growth, mass / unseeded mass)}``: the growth rate (1/d) over
        the last half of the run, and the mass in the tanks at its end over that
        of ``state``.
    """
    index = plant.states_by_unit(np.arange(np.asarray(state).size))
    seeded = np.array(state, dtype=float)
    columns = {x: [] for x in GAOS}
    for tank in plant.activated_sludge_reactors():
        where = np.asarray(index[tank], dtype=int)
        for x, glycogen in GAOS.items():
            seeded[where[model.species_index[x]]] += SEED_GAO
            seeded[where[model.species_index[glycogen]]] += 0.3 * SEED_GAO
            columns[x].append((where[model.species_index[x]], float(plant.units[tank].volume)))
    run = ImplicitEuler(plant, rtol=1e-3, atol=1e-2) if run is None else run
    half = STABILITY_DAYS / 2
    middle = run(params, seeded, half)
    end = run(params, middle, half)

    def mass(values, x):
        return sum(float(values[i]) * volume for i, volume in columns[x])

    return {
        x: (
            math.log(mass(end, x) / mass(middle, x)) / half,
            mass(end, x) / max(mass(state, x), 1e-12),
        )
        for x in GAOS
    }


def is_stable(invasion):
    """Whether each GAO group dies back, or is within 1 % of its steady mass."""
    return all(growth < 0.0 or abs(ratio - 1.0) < 0.01 for growth, ratio in invasion.values())


def imbalances(plant, params, state):
    """|imbalance| over the inflow of COD, N and P over a day from ``state``."""
    solution = run_from(plant, params, state, 1.0, np.linspace(0.0, 1.0, 5))
    balance = plant.mass_balance(solution, params=params)
    return {q: abs(balance[q].imbalance) / balance[q].inflow for q in ("COD", "N", "P")}


def run_all(plant_name, folder, record):
    """Every run of ``plant_name``: the main case from every start, its GAO
    invasion and balances, every range end from each distinct main state, and the
    papers' constants from the first start. About an hour and a half on 2 cores.

    Parameters
    ----------
    plant_name : {"Hardenberg", "Holten"}
        The plant.
    folder : path-like
        Where the organic P variant's model files go.
    record : callable
        ``record(run, result)``, called after each run with its name and a dict:
        ``quantities``, ``q_waste`` and ``state``, or ``error`` for a run whose
        solver failed or did not converge.
    """
    cases = HARDENBERG_CASES if plant_name == "Hardenberg" else HOLTEN_CASES
    main = cases["main"]
    model = model_with_organic_p(main.organic_p, folder)
    plant, params = build(plant_name, model, main)
    run = ImplicitEuler(plant)

    def solve(name, model, plant, params, y0, run):
        try:
            found = steady(plant_name, plant, model, params, y0, run)
        except RuntimeError as error:
            record(name, {"error": f"{type(error).__name__}: {error}"})
            return None
        result = {
            "quantities": quantities(plant_name, model, found.streams),
            "q_waste": found.q_waste,
            "state": np.asarray(found.state),
        }
        record(name, result)
        return result

    mains = [
        solve(f"main, {start}", model, plant, params, start_state(plant, model, start), run)
        for start in STARTS
    ]
    mains = [m for m in mains if m is not None]
    mains = [mains[i] for i in distinct([m["quantities"] for m in mains])]
    precise = ImplicitEuler(plant, rtol=1e-3, atol=1e-2)
    for i, result in enumerate(mains):
        at = at_waste(plant_name, plant, params, result["q_waste"])
        record(f"GAO invasion, main state {i}", gao_invasion(plant, model, at, result["state"], precise))
        record(f"balances, main state {i}", imbalances(plant, at, result["state"]))
    published = with_values(plant, model, published_values(plant_name, main.ph), main.temperature_c)
    solve("published constants", model, plant, published, start_state(plant, model, "nitrifying"), run)
    for name, case in cases.items():
        if name == "main":
            continue
        if replace(case, temperature_c=main.temperature_c) == main:  # only a parameter differs
            here = (model, plant, with_values(plant, model, {}, case.temperature_c), run)
        else:
            own = model if case.organic_p == main.organic_p else model_with_organic_p(case.organic_p, folder)
            built, at = build(plant_name, own, case)
            here = (own, built, at, ImplicitEuler(built))
        for i, result in enumerate(mains):
            solve(f"{name}, from main state {i}", *here[:3], result["state"], here[3])


# --- The rules -------------------------------------------------------------------------

#: Counted quantities: {(zone, variable): (low, high)}.
HARDENBERG_BANDS = {
    (t.zone, t.variable): measured_band(t) for t in TABLE_3 if informative(measured_band(t))
}
HOLTEN_BANDS = {
    (z, v): (band("measured", z, v).low, band("measured", z, v).high)
    for z in ZONES
    for v in VARIABLES
    if band("measured", z, v).informative
}
BANDS = {"Hardenberg": HARDENBERG_BANDS, "Holten": HOLTEN_BANDS}
NITRATE = {"Hardenberg": ("effluent", "NOx"), "Holten": ("aerobic", "NO3")}
ANAEROBIC_P = {"Hardenberg": ("R1", "PO4"), "Holten": ("anaerobic", "PO4")}
FINAL_P = {"Hardenberg": ("effluent", "PO4"), "Holten": ("aerobic", "PO4")}
FINAL_P_MAX = {"Hardenberg": 0.4 + 0.8, "Holten": 0.0 + 0.5 + 0.3}
#: The largest imbalance of COD, N or P over the inflow (rule 3), as the A2O test's.
BALANCE_TOLERANCE = 1e-4

HARDENBERG_STREAMS = {
    "R1": ("R1_3", "out"), "R2": ("R2", "out"), "R3": ("R36", "out"), "R4": ("R46", "out"),
    "effluent": ("settler", "overflow"), "waste": ("underflow", "waste"),
}  # fmt: skip
#: Holten's zone ends; the anaerobic one before the selector's return sludge.
HOLTEN_STREAMS = {
    "anaerobic": ("An4", "out"), "anoxic": ("Ax4", "out"), "simultaneous": ("Si2", "out"), "aerobic": ("Ae4", "out"),
}  # fmt: skip


def classify(values, low, high):
    """Rule 2 for one quantity: ``values`` in every case and from every start."""
    inside = [low <= v <= high for v in values]
    if all(inside):
        return "pass"
    return "depends on the input" if any(inside) else "miss"


def verdict(plant, results):
    """Rule 4.

    Parameters
    ----------
    plant : {"Hardenberg", "Holten"}
        The plant.
    results : list of dict
        ``{(zone, variable): value}`` of the main case from every start and of
        every range end.

    Returns
    -------
    described : bool
        Whether the plant is described.
    classes : dict
        Each counted quantity's class, and the final phosphate's.
    """
    classes = {
        key: classify([r[key] for r in results], low, high) for key, (low, high) in BANDS[plant].items()
    }
    passed = sum(c == "pass" for c in classes.values())
    final_p = classify([r[FINAL_P[plant]] for r in results], -math.inf, FINAL_P_MAX[plant])
    described = (
        3 * passed >= 2 * len(BANDS[plant])
        and classes[NITRATE[plant]] == "pass"
        and classes[ANAEROBIC_P[plant]] == "pass"
        and final_p == "pass"
    )
    return described, {**classes, FINAL_P[plant]: final_p}
