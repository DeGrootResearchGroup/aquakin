"""The plant-wide core (``plantwide_core``) and ASM2d on the same BSM1 plant.

The core's aerobic and anoxic processes are ASM2d's; its own choices are
fermentation as heterotroph growth, slower heterotroph decay without oxygen or
nitrate, and, without either, hydrolysis first-order in the slowly
biodegradable organics (``kH_AN``) alongside ASM2d's heterotroph hydrolysis. Both models run
on ``build_bsm1`` (open loop, BSM1's kLa) with BSM1's constant dry-weather
influent. The comparison with BSM1's published results uses the benchmark's
settler (ten-layer Takács); the comparisons of the two models with each other use
the ideal clarifier, which solves faster and is the same for both. The influent is
carried into each model's species:

- readily biodegradable substrate ``SS`` as fermentable ``SF``, inert products
  ``XP`` with the particulate inerts ``XI``;
- total nitrogen kept: ammonium is what the influent's total N leaves after the
  model's own organic N contents;
- alkalinity as inorganic carbon for the core (by its CO2 molar mass); ASM2d gets
  alkalinity and phosphate in excess (its growth is limited by both, the core's
  by neither).

Two comparisons:

- *aligned*: the core's own anaerobic processes switched off (``q_FE`` 0,
  ``eta_b_AN``, ``eta_b_AN_AUT`` and ``eta_b_NOX_AUT`` 1, ``kH_AN`` 0), and ASM2d's fermentation (``qfe`` 0); both
  then hydrolyze at ASM2d's ``etafe``. ASM2d's inert solids get the core's N
  content (``with_inert_n``). The two then share every process, and their
  steady states should agree;
- *as shipped*: each model with its defaults, to measure what the core's
  choices change on a nitrifying-denitrifying plant.

Run as a script to print every table of the README: the two comparisons at
20 C (with ASM2d's positivity limiter on and off), the plant-wide core and
nitrite levels at 15 and 20 C, and the nitrite level with Hiatt & Grady's
NOB oxygen half-saturation (about 15 minutes).
"""

from __future__ import annotations

import dataclasses
import tempfile
import warnings
from pathlib import Path

import jax.numpy as jnp

import aquakin
from aquakin.plant.bsm import build_bsm1
from aquakin.plant.bsm.bsm1 import BSM1_DO_SATURATION, BSM1_KLA, BSM1_Q_AVG
from aquakin.plant.bsm.bsm2 import BSM2_ASM1_PARAMETERS
from aquakin.plant.bsm.warmstart import BSM1_WARM_REACTOR_COMPOSITION
from aquakin.plant.cstr import Aeration

CORE = Path(__file__).resolve().parents[1] / "models" / "plantwide_core.yaml"
NITRITE = CORE.parent / "plantwide_nitrite.yaml"

# BSM1's constant (flow-weighted dry-weather) influent, ASM1 species, g/m3
# (alkalinity mol/m3): Copp (2002), the COST benchmark, Table 5.1.
BSM1_INFLUENT = {
    "SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17, "XB_A": 0.0,
    "XP": 0.0, "SO": 0.0, "SNO": 0.0, "SNH": 31.56, "SND": 6.95, "XND": 10.59,
    "SALK": 7.0,
}  # fmt: skip
EXCESS = 1.0e6  # ASM2d's phosphate and alkalinity, far above their half-saturations
# EXCESS is meant, though no real water holds that much alkalinity.
warnings.filterwarnings("ignore", category=aquakin.ImplausibleConcentrationWarning)
# Phosphate for the plant-wide levels that carry it: BSM1's influent has none,
# and 10 g P/m3 keeps growth unlimited by it (half-saturation 0.01 g P/m3).
PLANTWIDE_PO4 = 10.0
# AOB share of ASM1's nitrifiers, by the two groups' yields in the nitrite
# level (Hiatt & Grady 2008: 0.18 and 0.06 g COD/g N).
AOB_SHARE = 0.18 / (0.18 + 0.06)


def asm1_total_n(values):
    """Total nitrogen of an ASM1 composition: its TKN (``aquakin.derived_TKN``,
    biomass N at ``i_XB`` and inert N at ``i_XP`` on both ``XP`` and ``XI``)
    plus nitrate, with the benchmarks' N contents (0.08 and 0.06 g N/g COD,
    BSM1's and BSM2's shared ASM1 set).

    Parameters
    ----------
    values : dict
        ASM1 concentrations by species name, g/m3.

    Returns
    -------
    float
        Total nitrogen, g N/m3.
    """
    asm1 = aquakin.load_model("asm1")
    C = jnp.array([values.get(s, 0.0) for s in asm1.species])
    tkn = aquakin.derived_TKN(
        C, asm1, i_XB=BSM2_ASM1_PARAMETERS["i_XB"], i_XP=BSM2_ASM1_PARAMETERS["i_XP"]
    )
    return float(tkn) + values["SNO"]


def carry_over(model, values):
    """An ASM1 composition in ``model``'s species (a plant-wide level or
    ``asm2d``), its total N kept by putting the difference in ammonium.

    A level with two-step nitrification gets ASM1's nitrifiers as AOB and NOB
    in the ratio of their yields; a level with phosphate but no alkalinity
    state (from the bio-P level on) gets phosphate at a non-limiting
    ``PLANTWIDE_PO4``.

    Parameters
    ----------
    model : CompiledModel
        A plant-wide level or ``asm2d``.
    values : dict
        ASM1 concentrations by species name, g/m3 (alkalinity mol/m3).

    Returns
    -------
    dict
        Concentrations by ``model``'s species names.
    """
    out = {
        "SF": values["SS"], "SI": values["SI"], "XS": values["XS"], "XH": values["XB_H"],
        "XI": values["XI"] + values["XP"], "SO2": values["SO"], "SNO3": values["SNO"],
    }  # fmt: skip
    if "XAUT" in model.species_index:
        out["XAUT"] = values["XB_A"]
    else:
        out["XAOB"] = AOB_SHARE * values["XB_A"]
        out["XNOB"] = (1.0 - AOB_SHARE) * values["XB_A"]
    if "SIC" in model.species_index:
        # Alkalinity as bicarbonate carbon: ASM1's SALK (mol/m3) to mol/L, then
        # to the model's g C/m3 by its declared CO2 molar mass.
        out["SIC"] = values["SALK"] / 1000.0 * model.gases.by_gas("CO2").molar_mass
        if "SPO4" in model.species_index:
            out["SPO4"] = PLANTWIDE_PO4
    else:
        out["SALK"] = EXCESS
        out["SPO4"] = EXCESS
    comp = model.composition()
    oxidized = ("SNO3", "SNO2")
    organic_n = sum(comp.get(s, {}).get("N", 0.0) * v for s, v in out.items() if s not in oxidized)
    out["SNH4"] = asm1_total_n(values) - organic_n - values["SNO"]
    return out


def with_inert_n(asm2d, content):
    """``asm2d`` whose particulate inerts hold ``content`` g N/g COD, for the
    aligned comparison: the two models then have the same contents.

    Parameters
    ----------
    asm2d : CompiledModel
        The shipped model, for its positivity threshold.
    content : float
        The N content of ``XI``, g N/g COD.

    Returns
    -------
    CompiledModel
        The variant.
    """
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "asm2d_inert_n.yaml"
        path.write_text(
            "model: {name: asm2d, extends: asm2d}\n"
            f"parameters:\n  iN_XI: {{value: {content!r}}}\n",
            encoding="utf-8",
        )
        variant = aquakin.load_model_from_file(path)
    return dataclasses.replace(variant, positivity_threshold=asm2d.positivity_threshold)


def aligned_parameters(plant, model):
    """The plant's parameters with the processes the two models do not share
    switched off (see the module docstring).

    Parameters
    ----------
    plant : Plant
        BSM1 on ``model``.
    model : CompiledModel
        ``plantwide_core`` or ``asm2d``.

    Returns
    -------
    jnp.ndarray
        The plant's parameter vector.
    """
    p = plant.default_parameters()
    if model.name == "plantwide_core":
        settings = {"q_FE": 0.0, "eta_b_AN": 1.0, "eta_b_AN_AUT": 1.0,
                    "eta_b_NOX_AUT": 1.0, "kH_AN": 0.0}
    else:
        settings = {"qfe": 0.0}
    for name, value in settings.items():
        p = p.at[plant.parameter_index(f"{model.name}.{name}")].set(value)
    return p


def bsm1_plant(model, T=None, benchmark_settler=False):
    """BSM1 on ``model``, aerated in tanks 3 to 5 at BSM1's kLa, its influent added.

    Parameters
    ----------
    model : CompiledModel
        The activated-sludge model.
    T : float, optional
        Temperature, K, at pH 7 where the model reads one; ``build_bsm1``'s default conditions if not
        given.
    benchmark_settler : bool, optional
        Settle in BSM1's ten-layer Takács settler with its own minimum-flux
        rule; in the ideal clarifier (default) otherwise.

    Returns
    -------
    plant : Plant
        The plant.
    y0 : jnp.ndarray
        Its initial state, every reactor at BSM1's warm-start composition.
    """
    # A model that declares dissolved gases has them stripped by the air
    # (the core's hydrogen, methane, nitrogen and CO2); ASM2d declares none.
    stripped = "model" if model.gases is not None else None
    aeration = {
        f"tank{i + 1}": Aeration(
            kla=kla, do_sat=BSM1_DO_SATURATION, species="SO2", stripped=stripped
        )
        for i, kla in enumerate(BSM1_KLA)
        if kla > 0
    }
    conditions = None
    if T is not None:  # asm2d reads no pH
        conditions = {n: v for n, v in {"T": T, "pH": 7.0}.items() if n in model.conditions_required}
    settler = (
        {"use_takacs": True, "settler_interface_flux": "takacs"}
        if benchmark_settler
        else {"use_takacs": False}
    )
    plant = build_bsm1(model, aeration=aeration, conditions=conditions, **settler)
    plant.add_influent(
        "feed",
        model.influent(carry_over(model, BSM1_INFLUENT), Q=BSM1_Q_AVG),
        to=plant.influent_endpoint,
    )
    warm = model.concentrations(carry_over(model, BSM1_WARM_REACTOR_COMPOSITION), base="zero")
    y0 = plant.initial_state(overrides=dict.fromkeys(plant.activated_sludge_reactors(), warm))
    return plant, y0


def run(model, params=None, T=None, benchmark_settler=False):
    """BSM1's steady state on ``model``.

    Parameters
    ----------
    model : CompiledModel
        The activated-sludge model.
    params : jnp.ndarray, optional
        The plant's parameter vector; its defaults if not given.
    T : float, optional
        Temperature, K (see ``bsm1_plant``).
    benchmark_settler : bool, optional
        BSM1's Takács settler instead of the ideal clarifier (see
        ``bsm1_plant``).

    Returns
    -------
    dict
        ``plant``, ``model``, ``steady`` (the steady-state result) and
        ``params``.
    """
    plant, y0 = bsm1_plant(model, T, benchmark_settler)
    params = plant.default_parameters() if params is None else params
    steady = plant.steady_state(params=params, y0=y0, tol=1e-9, max_iter=2000)
    return dict(plant=plant, model=model, steady=steady, params=params)


SUMMARY_SPECIES = (
    "SNH4", "SNO2", "SNO3", "SO2", "SF", "XH", "XS", "XI", "XAUT", "XAOB", "XNOB", "SPRO", "SH2",
)


def summary(result, species=SUMMARY_SPECIES):
    """Tank 5 at the steady state (the settler reacts nothing, so at steady
    state tank 5's solubles are the effluent's).

    Parameters
    ----------
    result : dict
        What ``run`` returns.
    species : sequence of str, optional
        The species to report; one the model lacks reads 0.

    Returns
    -------
    dict
        Tank 5's concentration by species name, g/m3.
    """
    plant, model = result["plant"], result["model"]
    tank5 = plant.states_by_unit(result["steady"].state)["tank5"]

    def at(name):
        """Tank 5's concentration of ``name``, or 0 if the model lacks it."""
        return float(tank5[model.species_index[name]]) if name in model.species_index else 0.0

    return {name: at(name) for name in species}


def print_table(title, rows, species):
    """Print ``rows`` (label -> ``summary``) as a table of ``species``.

    Parameters
    ----------
    title : str
        The table's heading.
    rows : dict
        Label to tank 5's concentrations, as ``summary`` returns them.
    species : sequence of str
        The columns.
    """
    print(f"\n{title}")
    print(f"{'':44s}" + "".join(f"{k:>10s}" for k in species))
    for label, r in rows.items():
        print(f"{label:44s}" + "".join(f"{r[k]:10.3f}" for k in species))


def against_asm2d(core, asm2d):
    """The core and ASM2d at 20 C, aligned and as shipped, ASM2d with and
    without its positivity limiter (the README's *Against ASM2d* table).

    Parameters
    ----------
    core, asm2d : CompiledModel
        The plant-wide core and the shipped ``asm2d``.

    Returns
    -------
    dict
        Label to tank 5's concentrations.
    """
    same_n = with_inert_n(asm2d, core.composition()["XI"]["N"])
    without_limiter = dataclasses.replace(same_n, positivity_threshold=None)
    cases = (
        ("core, aligned", core, True),
        ("ASM2d, aligned, without its positivity limiter", without_limiter, True),
        ("ASM2d, aligned, with its limiter", same_n, True),
        ("core, as shipped", core, False),
        ("ASM2d, as shipped", asm2d, False),
    )
    rows = {}
    for label, model, aligned in cases:
        plant, _ = bsm1_plant(model)
        params = aligned_parameters(plant, model) if aligned else None
        rows[label] = summary(run(model, params))
    return rows


def by_temperature(core, nitrite, asm2d):
    """The core and the nitrite level as shipped at 15 and 20 C with BSM1's own
    settler (the README's benchmark table), and the nitrite level with Hiatt &
    Grady's (2008) NOB oxygen half-saturation, 1.2 g O2/m3, and ASM2d
    at 15 C, both in the ideal clarifier.

    Parameters
    ----------
    core, nitrite, asm2d : CompiledModel
        The plant-wide core and nitrite levels, and the shipped ``asm2d``.

    Returns
    -------
    dict
        Label to tank 5's concentrations.
    """
    rows = {}
    for T in (288.15, 293.15):
        for label, model in (("core", core), ("nitrite level", nitrite)):
            rows[f"{label}, {T - 273.15:.0f} C"] = summary(run(model, T=T, benchmark_settler=True))
        plant, _ = bsm1_plant(nitrite, T)
        params = plant.default_parameters()
        params = params.at[plant.parameter_index(f"{nitrite.name}.KO2_NOB")].set(1.2)
        rows[f"nitrite level, NOB oxygen K 1.2, {T - 273.15:.0f} C"] = summary(run(nitrite, params, T))
    rows["ASM2d, 15 C"] = summary(run(asm2d, T=288.15))
    return rows


if __name__ == "__main__":
    core = aquakin.load_model_from_file(CORE)
    asm2d = aquakin.load_model("asm2d")
    nitrite = aquakin.load_model_from_file(NITRITE)
    print_table("Against ASM2d (20 C, tank 5, g/m3)", against_asm2d(core, asm2d),
                ("SNH4", "SNO3", "XH", "XS", "SPRO", "SH2"))  # fmt: skip
    print_table("By temperature (tank 5, g/m3)", by_temperature(core, nitrite, asm2d),
                ("SNH4", "SNO2", "SNO3", "SO2", "XAUT", "XAOB", "XNOB"))  # fmt: skip
