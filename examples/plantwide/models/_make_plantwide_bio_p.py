"""Write ``plantwide_bio_p.yaml``: the bio-P level of the plant-wide model.

It extends ``plantwide_core`` with phosphate, phosphorus contents and three
carbon-storing populations after López-Vázquez et al. (2009): PAOs
(*Accumulibacter*, metabolic TU Delft form) and two GAO groups
(*Competibacter*, *Alphaproteobacteria*-GAO). The design and every choice
below are in ``.claude/notes/plantwide-model-design.md`` (decisions 8-12);
the source and its corrections are in ``../lopez_vazquez_2009/``.

The stoichiometric coefficients are computed here from the source's metabolic
yields (its Appendices 2-4, corrected) and converted from C-mmol to the
model's g COD, g N, g P and g C, so they are numbers in the YAML; the
closures (N, P, C, and O2 for COD) are left to ``auto``. Run from this
directory: ``python _make_plantwide_bio_p.py``. The YAML is never edited by
hand: change this script and run it (``--check`` compares instead of writing,
as the tests do).

Form (decision 10): each population stores PHA in two pools by origin, made
from acetate (``..._AC``) and from propionate (``..._PR``), each with its
composition at pH 7, so the aerobic yields are constants. Every pH effect is
carried in a rate: a "transport energy" process runs at the uptake rate times
alpha(pH), with a COD-balanced stoichiometry (in g COD the anaerobic
stoichiometry is linear in alpha). The PAO aerobic rate constants follow the
acetate share of the PAO's stored PHA, where the source uses the influent's.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml
from _generated import write_or_check

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lopez_vazquez_2009"))
import model as reference  # noqa: E402  (after the sys.path insert: López-Vázquez's anaerobic stoichiometry)
import stoich  # noqa: E402  (after the sys.path insert: López-Vázquez's yield formulas, shared with the reference implementation)

CORE = HERE / "plantwide_core.yaml"
OUT = HERE / "plantwide_bio_p.yaml"

# g COD per C-mol (degree of reduction x 8) and molar masses.
COD = dict(HAc=32.0, HPr=112.0 / 3.0, GLY=32.0, PHB=36.0, PHV=38.4, PH2MV=40.0)
COD_X = stoich.COD_X  # biomass CH1.84 O0.5 N0.19 P0.015
P_G, N_G, C_G = 31.0, 14.0, 12.0
NO3_COD = 40.0 / 14.0  # g COD accepted per g NO3-N reduced to N2
PH_REF = 7.0
DELTA_AEROBIC = 1.85
# Anoxic ATP/NADH ratio giving the TU Delft anoxic/aerobic yield ratio on PHB
# (asm2d_tud: 1.39 / 1.72); the anoxic P and glycogen yields then land within
# about 10% of its values.
DELTA_ANOXIC = 0.928
# The reference implementation's names for the three populations.
REFERENCE_POP = dict(PAO="PAO", GAOC="CMP", GAOA="ALP")

POPS = dict(
    PAO=dict(X="XPAO", GLY="XGLY_PAO", AC="XPHA_PAO_AC", PR="XPHA_PAO_PR", label="PAOs (Accumulibacter)",
             population="Phosphorus-accumulating organisms"),
    GAOC=dict(X="XGAOC", GLY="XGLY_GAOC", AC="XPHA_GAOC_AC", PR="XPHA_GAOC_PR", label="Competibacter GAOs",
              population="Glycogen-accumulating organisms (Competibacter)"),
    GAOA=dict(X="XGAOA", GLY="XGLY_GAOA", AC="XPHA_GAOA_AC", PR="XPHA_GAOA_PR", label="Alphaproteobacteria-GAOs",
              population="Glycogen-accumulating organisms (Alphaproteobacteria)"),
)


# The core's anaerobic groups with a phosphate affinity of their own: the
# propionate oxidizers, the acetoclastic and the hydrogenotrophic methanogens.
ANAEROBES = ("PRO", "AC", "H2M")


def switch_group(pop: str) -> str:
    """The group whose oxygen and nitrate constants a population's switches use.

    Parameters
    ----------
    pop : {"PAO", "GAOC", "GAOA"}
        The population.

    Returns
    -------
    str
        ``"PAO"``, or ``"GAO"`` for both GAO groups.
    """
    return "PAO" if pop == "PAO" else "GAO"


def num(x: float) -> float:
    """Round a number to 10 significant digits, so the YAML holds short, stable values.

    Parameters
    ----------
    x : float
        The number.

    Returns
    -------
    float
        ``x`` rounded to 10 significant digits.
    """
    return float(f"{x:.10g}")


def pool_composition(pop: str, origin: str) -> tuple[float, float, float]:
    """(PHB, PHV, PH2MV) C-fractions of a pool: the PHA made from its acid at
    PH_REF (López-Vázquez et al. Table 1 and Appendix 2, as the reference
    implementation writes them).

    Parameters
    ----------
    pop : {"PAO", "GAOC", "GAOA"}
        The population.
    origin : {"AC", "PR"}
        The acid the pool is made from.

    Returns
    -------
    tuple of float
        The three C-fractions, summing to 1.
    """
    acid = "HAc" if origin == "AC" else "HPr"
    made = reference.anaerobic_stoich(REFERENCE_POP[pop], acid, PH_REF)
    parts = tuple(made.get(k, 0.0) for k in ("PHB", "PHV", "PH2MV"))
    tot = sum(parts)
    return tuple(p / tot for p in parts)


def pool_cod(comp) -> float:
    """g COD per C-mol of a pool.

    Parameters
    ----------
    comp : tuple of float
        The pool's PHB, PHV and PH2MV C-fractions (``pool_composition``).

    Returns
    -------
    float
        The pool's COD, g COD per C-mol.
    """
    return sum(f * COD[k] for f, k in zip(comp, ("PHB", "PHV", "PH2MV"), strict=True))


def pool_yields(pop: str, origin: str, delta: float) -> dict:
    """Yields on a PHA pool for the zone's ATP/NADH ratio (Appendix 3).

    Sets ``stoich.DELTA`` to ``delta`` before computing them.

    Parameters
    ----------
    pop : {"PAO", "GAOC", "GAOA"}
        The population.
    origin : {"AC", "PR"}
        The acid the pool is made from.
    delta : float
        ATP per NADH: ``DELTA_AEROBIC`` with oxygen, ``DELTA_ANOXIC`` with
        nitrate.

    Returns
    -------
    dict
        ``stoich.yields`` of the pool's composition: ``Y_SX``, ``Y_SGLY`` and
        ``Y_SPP`` in C-mol biomass, C-mol glycogen and P-mol poly-P per C-mol
        PHA (``Y_SPP`` only for the PAOs), the oxygen yields per mol O2, and
        ``redox_pha``.
    """
    stoich.DELTA = delta
    return stoich.yields(*pool_composition(pop, origin), pao=(pop == "PAO"))


def m_s_per_atp(pop: str, origin: str, delta: float) -> float:
    """Maintenance on PHA per unit of the maintenance ATP requirement.

    C-mol PHA per ATP-mol (Appendix 3: m_S = 12 m_ATP / (6 lambda + 27 lambda
    delta + 8 beta + 30 beta delta)), with the zone's ATP/NADH ratio
    ``delta``: less ATP per NADH with nitrate, so more PHA burnt for the same
    ATP.

    Parameters
    ----------
    pop : {"PAO", "GAOC", "GAOA"}
        The population.
    origin : {"AC", "PR"}
        The acid the pool is made from.
    delta : float
        ATP per NADH in the zone.

    Returns
    -------
    float
        m_S / m_ATP, C-mol PHA per ATP-mol.
    """
    return stoich.maintenance_per_atp(*pool_composition(pop, origin), delta=delta)


# --- species -----------------------------------------------------------------

def biomass_composition() -> dict:
    """Composition of the PAO and GAO biomass, CH1.84 O0.5 N0.19 P0.015, per g COD.

    Returns
    -------
    dict of str to float
        ``COD`` (1), ``N`` (g N/g COD), ``P`` (g P/g COD) and ``C``
        (g C/g COD).
    """
    return dict(COD=1.0, N=num(0.19 * N_G / COD_X), P=num(0.015 * P_G / COD_X), C=num(C_G / COD_X))


def species() -> list[dict]:
    """The bio-P level's species entries.

    Phosphate, the phosphorus contents of the core's organics and biomass,
    poly-P, and for each population its biomass, glycogen and two PHA pools.

    Returns
    -------
    list of dict
        The species, as YAML mappings (new species in full, core species with
        only their added phosphorus content).
    """
    out = [
        dict(name="SPO4", phase="soluble", units="g_P/m3", default_concentration=5.0,
             description="Ortho-phosphate", composition=dict(P=1.0)),
        # Phosphorus contents of the core's organics and biomass (ASM2d).
        *(dict(name=n, phase=phase, composition=dict(P=p)) for n, phase, p in (
            ("SF", "soluble", 0.01), ("SI", "soluble", 0.0), ("XI", "particulate", 0.01),
            ("XS", "particulate", 0.01), ("XH", "particulate", 0.02), ("XAUT", "particulate", 0.02),
            ("XPRO", "particulate", 0.02), ("XAC", "particulate", 0.02), ("XH2M", "particulate", 0.02))),
        dict(name="XPP", phase="particulate", units="g_P/m3", default_concentration=10.0,
             description="Polyphosphate stored by the PAOs", composition=dict(P=1.0)),
    ]
    for pop, s in POPS.items():
        out.append(dict(name=s["X"], phase="particulate", units="g_COD/m3", default_concentration=1.0,
                        description=s["label"] + "; storage polymers excluded",
                        composition=biomass_composition()))
        out.append(dict(name=s["GLY"], phase="particulate", units="g_COD/m3", default_concentration=0.1,
                        description=f"Glycogen stored by the {s['label']}",
                        composition=dict(COD=1.0, C=num(C_G / COD["GLY"]))))
        for origin, what in (("AC", "acetate"), ("PR", "propionate")):
            c = pool_cod(pool_composition(pop, origin))
            out.append(dict(name=s[origin], phase="particulate", units="g_COD/m3", default_concentration=0.0,
                            description=f"PHA made from {what} by the {s['label']} (fixed composition at pH 7)",
                            composition=dict(COD=1.0, C=num(C_G / c))))
    return out


def populations() -> list[dict]:
    """The bio-P level's populations: the PAOs and the two GAO groups.

    Each stores glycogen and two PHA pools, and grows anaerobically on acetate
    and propionate and aerobically or anoxically on its stored PHA; the PAOs
    also store polyphosphate.

    Returns
    -------
    list of dict
        The ``populations:`` entries.
    """
    out = []
    for pop, s in POPS.items():
        stores = [s["GLY"], s["AC"], s["PR"]] + (["XPP"] if pop == "PAO" else [])
        out.append(dict(name=pop, biomass=s["X"], stores=stores,
                        substrates=["SA", "SPRO", s["AC"], s["PR"]], description=s["population"]))
    return out


# --- parameters ----------------------------------------------------------------

def per_day(q_cmol_per_h: float, cod_numerator: float) -> float:
    """C-mol/(C-mol X h) of a compound -> g COD (or g P) per g COD X per day.

    Parameters
    ----------
    q_cmol_per_h : float
        Specific rate, C-mol (or P-mol) of the compound per C-mol biomass per
        hour.
    cod_numerator : float
        The compound's g COD per C-mol (or g P per P-mol).

    Returns
    -------
    float
        The rate in g COD (or g P) per g COD biomass per day.
    """
    return num(q_cmol_per_h * 24.0 * cod_numerator / COD_X)


def parameters() -> dict:
    """The bio-P level's parameters.

    Returns
    -------
    dict of str to dict
        Each parameter's YAML entry: ``value`` and ``units``, and where
        estimated its ``bounds``, ``transform`` and ``prior``, and its
        ``description`` and ``reference`` where it has them.
    """
    p = {}

    def add(name, value, units, bounds=None, transform="positive_log", prior=None, reference=None,
            description=None):
        """Record parameter ``name`` in ``p``; returns nothing."""
        entry = dict(value=num(value), units=units)
        if bounds:
            entry.update(bounds=[num(b) for b in bounds], transform=transform)
        if prior:
            entry["prior"] = dict(mean=num(prior[0]), std=num(prior[1]))
        if description is not None:
            entry["description"] = description
        if reference is not None:
            entry["reference"] = reference
        p[name] = entry

    # Anaerobic uptake (Appendix 5), per g COD biomass per day at 20 C.
    add("q_PAO_HAc", per_day(0.20, COD["HAc"]), "1/d", bounds=(1, 20))
    add("q_PAO_HPr", per_day(0.20, COD["HPr"]), "1/d", bounds=(1, 20))
    add("q_GAOC_HAc", per_day(0.22, COD["HAc"]), "1/d", bounds=(1, 20))
    add("q_GAOC_HPr", per_day(0.01, COD["HPr"]), "1/d", bounds=(0.01, 5))
    add("q_GAOA_HAc", per_day(0.11, COD["HAc"]), "1/d", bounds=(0.5, 10))
    add("q_GAOA_HPr", per_day(0.22, COD["HPr"]), "1/d", bounds=(1, 20))
    # Above 20 C the GAO uptake rates stop rising (0.24 or 0.13
    # C-mmol/(C-mmol h); Competibacter's on propionate stays at 0.01).
    add("qmax_ratio_GAOC", 0.24 / 0.22, "-")
    add("qmax_ratio_GAOA_HAc", 0.13 / 0.11, "-")
    add("qmax_ratio_GAOA_HPr", 0.24 / 0.22, "-")
    # Transport energy alpha(pH) (P-mol or C-mol glycogen per C-mol VFA):
    # PAO on acetate 0.16 pH - 0.7985 (Filipe et al. 2001); PAO on propionate
    # 0.18 (+0.20 per pH unit above 7.5); GAO on acetate 0.057 pH - 0.34.
    add("alpha_PAO_HAc_slope", 0.16, "1/pH")
    # The source's value (Filipe et al.; decision 13) gives 0.57 P-mol/C-mol
    # released at pH 7. Fits are spread and lower at full scale (Smolders et al.
    # 0.48 in the lab, TU Delft full-scale about 0.36, intercept -1.01), so the
    # bounds take them in and the prior's two standard deviations reach -1.0.
    add("alpha_PAO_HAc_int", -0.7985, "-", bounds=(-1.1, -0.6), transform="none",
        prior=(-0.7985, 0.1))
    add("alpha_PAO_HPr", 0.18, "-")
    add("alpha_GAO_HAc_slope", 0.057, "1/pH")
    add("alpha_GAO_HAc_int", -0.34, "-")
    # Anaerobic maintenance: PAO poly-P (2.35e-3 P-mmol/(C-mmol h)); GAO glycogen
    # (4.7e-3 C-mmol/(C-mmol h), Zeng et al. 2003a).
    add("m_ANA_PAO", per_day(2.35e-3, P_G), "g_P/g_COD/d")
    add("m_ANA_GAO", per_day(4.7e-3, COD["GLY"]), "1/d")
    # Aerobic storage and growth constants at 20 C, C-mol/(C-mol h) (Appendix 5,
    # Table 4): the PAO's by the origin of the PHA it uses.
    for name, v in dict(
        k_PHA_PAO_AC=0.80, k_PHA_PAO_PR=0.33, k_GLY_PAO_AC=0.015, k_GLY_PAO_PR=0.008,
        k_PP_PAO_AC=0.020, k_PP_PAO_PR=0.002, k_PHA_GAOC=0.80 * 1.10, k_GLY_GAOC=0.30,
        k_PHA_GAOA=0.80 * 0.50, k_GLY_GAOA=0.06,
    ).items():
        add(name, v, "C-mol/(C-mol h)" if "PP" not in name else "P-mol/(C-mol h)")
    # Storage limits and switches (Appendix 7), in C-mol (P-mol) per C-mol biomass.
    add("fGLY_max_PAO", 0.27, "C-mol/C-mol")
    add("fGLY_max_GAO", 0.35, "C-mol/C-mol")
    add("fPP_max", 0.30, "P-mol/C-mol")
    add("K_fPHA", 0.01, "C-mol/C-mol")
    add("K_store", 0.01, "C-mol/C-mol")
    add("K_VFA_BIOP", 0.001 * 32.0, "g_COD/m3")
    # Depletion switches on the stored polymers, written on their fractions of
    # the biomass so that a population's growth does not depend on its own
    # size (an absolute switch throttles a rare population and makes the PAO /
    # GAO outcome in a plant depend on its history). The source's 0.01 C-mmol/L
    # (P-mmol/L) at its 30 C-mmol/L starting biomass.
    add("K_fGLY", 0.01 / 30.0, "C-mol/C-mol")
    add("K_fPP", 0.01 / 30.0, "P-mol/C-mol")
    add("K_fPHA_store", 0.01 / 30.0, "C-mol/C-mol")
    add("K_PO4_BIOP", 0.01 * P_G, "g_P/m3")
    # Phosphate limitation of the core's growth (ASM2d K_P).
    add("KP_H", 0.01, "g_P/m3")
    # The nitrifiers' own phosphate affinity (decision 27), as ASM2d and Rieger
    # et al. (2001, Table 8, 0.01) list it. Where bio-P takes phosphate to
    # about 0.01 g P/m3 it limits nitrification; Meijer et al. (2001,
    # calibration step 2) lowered it alone to 0.001.
    add("KP_AUT", 0.01, "g_P/m3", bounds=(0.0001, 1.0),
        reference="Henze et al. (2000), IWA Scientific and Technical Report No. 9, Table 4.3 (nitrifying organisms' K_P)")
    # Oxygen and nitrate constants of the PAOs and of the GAOs (decision 30),
    # equal to the heterotrophs' by default. López-Vázquez et al. (2009,
    # Appendix 7) switch every population at 0.01 mmol O2/L, 0.32 g/m3.
    for group, source in (
        ("PAO", "Henze et al. (2000), IWA Scientific and Technical Report No. 9, Table 4.3 (phosphorus-accumulating organisms)"),
        ("GAO", "Our choice: the PAOs' value (Henze et al. 2000, Table 4.3); Lopez-Vazquez et al. (2009), Appendix 7, give 0.32 g O2/m3 and no nitrate constant"),
    ):
        add(f"KO2_{group}", 0.2, "g_O2/m3", bounds=(0.01, 2.0), reference=source)
        add(f"KNO3_{group}", 0.5, "g_N/m3", bounds=(0.05, 5.0), reference=source)
    # Phosphate affinities of the propionate oxidizers and both methanogen
    # groups, apart from the heterotrophs' KP_H.
    for group in ANAEROBES:
        add(f"KP_{group}", 0.01, "g_P/m3", bounds=(0.0001, 1.0),
            reference="Our choice: the heterotrophs' value (Henze et al. 2000, Table 4.3); no source held gives one")
    # Ammonium limitation of growth on stored PHA (decision 28); storage and
    # maintenance have none, as Meijer (2004, Table 7b, rows 13-20).
    add("KNH4_PAO", 0.05, "g_N/m3", bounds=(0.005, 0.5),
        description="Ammonium half-saturation of PAO growth on PHA",
        reference="Henze et al. (2000), IWA Scientific and Technical Report No. 9, Table 4.3; Meijer (2004), PhD thesis, TU Delft, Table 6b row 18")
    add("KNH4_GAO", 0.05, "g_N/m3", bounds=(0.005, 0.5),
        description="Ammonium half-saturation of the growth on PHA of both GAO groups; our own choice",
        reference="Our choice: the PAOs' value (Henze et al. 2000, Table 4.3); no source gives one for GAOs")
    # Anoxic reduction of the PAO and GAO aerobic rates (TU Delft etaNO_PAO; the
    # GAOs' is assumed equal).
    add("etaNO3_BIOP", 0.8, "-", bounds=(0.1, 1.0), transform="logit")
    # Decay without O2 and NO3 (decision 12), at the rate of the core's other
    # anaerobic groups: ASM2d's 0.2 1/d also runs in activated-sludge anaerobic
    # zones, where the source has none, and shifted its PAO-GAO competition by
    # up to 48 points at 30 C; 0.02 1/d stays within a few points.
    add("b_BIOP", 0.02, "1/d", bounds=(0.005, 0.5))
    # Temperature coefficients (per C) of Appendix 5, which the source's model
    # ran with; its Table 2 prints different values for some of them (PAO
    # uptake 1.054, GAO PHA degradation 1.141, glycogen production 1.090,
    # aerobic maintenance 1.054). PAO uptake and aerobic rates are constant
    # above 20 C (dT_capped); the GAO uptake rate is capped at its 20-30 C
    # value (qmax_ratio_*; Competibacter's propionate uptake at its 20 C one).
    for name, value in THETA.items():
        add(f"theta_{name}", value, "-")
    # GAO uptake falls with pH: 10^-pH / (K + 10^-pH) (Filipe et al. 2001a, as
    # Appendix 5).
    add("K_pH_GAO", 1.2e-8, "mol/L")
    # PAO propionate: transport energy rises by 0.2 P-mol per pH unit above
    # 7.5, and glycogen used falls by 0.2 C-mol per pH unit above 7
    # (Appendix 2).
    add("dalpha_PAO_HPr", 0.2, "-")
    add("dGLY_PAO_HPr", 0.2, "-")
    # Aerobic maintenance ATP requirement, ATP-mol/(C-mol h) in Appendix 3,
    # stated per day as every rate of the model is; the maintenance rates scale
    # with it through Zeng et al.'s m_S.
    add("m_ATP_AER", M_ATP_AER * 24, "1/d")
    return p


# --- expressions -----------------------------------------------------------------

THETA = dict(  # Appendix 5; decay as the core's heterotrophs (ASM2d, 2 ** 0.1)
    PAO_upt=1.095, PAO_ana=1.096, PAO_PHA=1.129, PAO_GLY=1.125, PAO_PP=1.031, PAO_maint=1.064,
    GAO_upt=1.211, GAO_ana=1.028, GAO_PHA=1.109, GAO_GLY=1.071, GAO_maint=1.046, decay=1.0717735,
)
M_ATP_AER = stoich.M_ATP_AER


def expressions() -> dict:
    """The bio-P level's named expressions.

    Nutrient limits, temperature and pH factors, the transport energies
    alpha(pH), and per population its storage fractions, pool shares and the
    Murnleitner kinetics drives of its aerobic storage (Appendix 6).

    Returns
    -------
    dict of str to str
        Expression name to expression text.
    """
    e = {
        "nutrient_limit": "monod([SNH4], KNH4_H) * monod([SPO4], KP_H)",
        "nutrient_limit_AN": "monod([SNH4], K_S_IN) * monod([SPO4], KP_H)",
        **{f"nutrient_limit_{g}": f"monod([SNH4], K_S_IN) * monod([SPO4], KP_{g})" for g in ANAEROBES},
        # Electron-acceptor switches of the PAOs and GAOs, on their own
        # constants; the GAOs have no anoxic process.
        "aerobic_PAO": "monod([SO2], KO2_PAO)",
        "anoxic_PAO": "monod_inh([SO2], KO2_PAO) * monod([SNO3], KNO3_PAO)",
        "anaerobic_PAO": "monod_inh([SO2], KO2_PAO) * monod_inh([SNO3], KNO3_PAO)",
        "aerobic_GAO": "monod([SO2], KO2_GAO)",
        "anaerobic_GAO": "monod_inh([SO2], KO2_GAO) * monod_inh([SNO3], KNO3_GAO)",
        # Temperature factors; the PAO's uptake and aerobic rates are capped at 20 C.
        "dT": "{T} - 293.15",
        "dT_capped": "min({T}, 293.15) - 293.15",
        # GAO uptake falls with pH (Filipe et al. 2001a, as the source).
        "ph_gao": "1 / (1 + K_pH_GAO * 10 ** {pH})",
        "alpha_PAO_HAc": "max(alpha_PAO_HAc_slope * {pH} + alpha_PAO_HAc_int, 0)",
        "alpha_PAO_HPr_pH": "alpha_PAO_HPr + dalpha_PAO_HPr * max({pH} - 7.5, 0)",
        "alpha_GAO_HAc": "max(alpha_GAO_HAc_slope * {pH} + alpha_GAO_HAc_int, 0)",
    }
    for pop, s in POPS.items():
        c_ac = num(pool_cod(pool_composition(pop, "AC")))
        c_pr = num(pool_cod(pool_composition(pop, "PR")))
        X = s["X"]
        if pop == "PAO":
            e["f_PP"] = "safe_div([XPP] / 31.0, x_C_PAO)"
        e[f"pha_C_{pop}"] = f"[{s['AC']}] / {c_ac} + [{s['PR']}] / {c_pr}"
        e[f"x_C_{pop}"] = f"[{X}] / {num(COD_X)}"
        e[f"f_PHA_{pop}"] = f"safe_div(pha_C_{pop}, x_C_{pop})"
        e[f"f_GLY_{pop}"] = f"safe_div([{s['GLY']}] / 32.0, x_C_{pop})"
        # Each pool's share of the PHA; without PHA, all of it counts as
        # acetate-derived (the reference implementation's PHB), so maintenance,
        # which does not use PHA, keeps running (Appendix 6).
        e[f"share_PR_{pop}"] = f"safe_div([{s['PR']}] / {c_pr}, pha_C_{pop})"
        e[f"share_AC_{pop}"] = f"1 - share_PR_{pop}"
        fmax = "fGLY_max_PAO" if pop == "PAO" else "fGLY_max_GAO"
        e[f"room_GLY_{pop}"] = f"max({fmax} - f_GLY_{pop}, 0)"
        # Murnleitner kinetics on the storage fractions (Appendix 6), C-mol/h
        # per unit rate constant.
        e[f"pha_drive_{pop}"] = (
            f"f_PHA_{pop} ** (2 / 3) * x_C_{pop} * monod(f_PHA_{pop}, K_fPHA)"
            " * monod([SPO4], K_PO4_BIOP)"
        )
        e[f"gly_drive_{pop}"] = (
            f"f_PHA_{pop} ** (2 / 3) / max(f_GLY_{pop}, 0.001) * x_C_{pop}"
            f" * room_GLY_{pop} / (room_GLY_{pop} + K_store)"
            f" * monod(f_PHA_{pop}, K_fPHA_store)"
        )
        store = f"monod(f_GLY_{pop}, K_fGLY)"
        if pop == "PAO":
            store += " * monod(f_PP, K_fPP)"
        e[f"ana_store_{pop}"] = store
    e["room_PP"] = "max(fPP_max - f_PP, 0)"
    e["pp_drive"] = (
        "1 / max(f_PP, 0.001) * room_PP / (room_PP + K_store) * x_C_PAO"
        " * monod(f_PHA_PAO, K_fPHA_store) * monod([SPO4], K_PO4_BIOP)"
    )
    return e


# --- reactions -------------------------------------------------------------------

def core_overrides() -> list[dict]:
    """Every core reaction also closes phosphorus on SPO4.

    Nitrifier growth, which has no nutrient limit in the core, is also limited
    by phosphate (``KP_AUT``).

    Returns
    -------
    list of dict
        One override per reaction of ``plantwide_core.yaml``: its name,
        ``SPO4: auto``, and ``P`` added to its ``conserved_for`` where it has
        one; and nitrifier growth's rate.
    """
    core = yaml.safe_load(CORE.read_text())
    out = []
    for r in core["reactions"]:
        entry = dict(name=r["name"], stoichiometry=dict(SPO4="auto"))
        if "conserved_for" in r:
            entry["conserved_for"] = list(r["conserved_for"]) + ["P"]
        if r["name"] == "growth_of_nitrifiers":
            entry["rate"] = f"{r['rate']} * monod([SPO4], KP_AUT)"
        out.append(entry)
    return out


def anoxic_acceptor(stoich_known: dict, cod: dict) -> float:
    """SNO3 coefficient closing COD with N2 as the product.

    The COD of the known terms (taken as their own units, g COD) over 40/14.

    Parameters
    ----------
    stoich_known : dict of str to float
        The reaction's known coefficients by species.
    cod : dict of str to float
        g COD per unit of each species in ``stoich_known``.

    Returns
    -------
    float
        The nitrate coefficient, g N per unit of reaction (negative: consumed).
    """
    return num(sum(v * cod[k] for k, v in stoich_known.items()) / NO3_COD)


def anaerobic_reactions(pop: str) -> list[dict]:
    """Anaerobic processes of one population.

    Acetate and propionate uptake into the PHA pools at their alpha = 0
    stoichiometry, the pH-dependent transport energy as its own process (and
    for the PAOs the propionate glycogen correction above pH 7), and anaerobic
    maintenance: poly-P for the PAOs, glycogen to PHA for the GAOs (Zeng et
    al. 2003a, Eq. 21).

    Parameters
    ----------
    pop : {"PAO", "GAOC", "GAOA"}
        The population.

    Returns
    -------
    list of dict
        The reactions, as YAML mappings.
    """
    s = POPS[pop]
    X, GLY, AC, PR = s["X"], s["GLY"], s["AC"], s["PR"]
    rx = []
    upt_T = "theta_PAO_upt ** dT_capped" if pop == "PAO" else None
    for acid, S, pool in (("HAc", "SA", AC), ("HPr", "SPRO", PR)):
        if pop == "PAO":
            rate = f"q_PAO_{acid} * {upt_T} * monod([{S}], K_VFA_BIOP) * [{X}] * ana_store_PAO * anaerobic_PAO"
        else:
            # Competibacter's propionate uptake keeps its 20 C value above 20 C;
            # the others step up to their 20-30 C values.
            ratio = f"qmax_ratio_{pop}_{acid}" if pop == "GAOA" else ("qmax_ratio_GAOC" if acid == "HAc" else "1")
            rate = (f"q_{pop}_{acid} * min(theta_GAO_upt ** dT, {ratio}) * ph_gao"
                    f" * monod([{S}], K_VFA_BIOP) * [{X}] * ana_store_{pop} * anaerobic_GAO")
        name = f"{pop}_uptake_of_{'acetate' if acid == 'HAc' else 'propionate'}"
        # Base stoichiometry at alpha = 0, per g COD acid, COD-balanced.
        if pop == "PAO" and acid == "HAc":
            gly, pp = 0.5, 0.25 * P_G / COD["HAc"]
        elif pop == "PAO":
            gly, pp = (1 / 3) * COD["GLY"] / COD["HPr"], (2 / 9) * P_G / COD["HPr"]
        elif acid == "HAc":
            gly, pp = 1.0, 0.0
        else:
            gly, pp = (2 / 3) * COD["GLY"] / COD["HPr"], 0.0
        st = {S: -1.0, GLY: -num(gly), pool: num(1.0 + gly), "SIC": "auto"}
        if pp:
            st.update({"XPP": -num(pp), "SPO4": "auto"})
        rx.append(dict(name=name, rate=rate, stoichiometry=st, conserved_for=["COD", "C", "P"]))
        # The pH-dependent transport energy, as its own process.
        if pop == "PAO":
            a = "alpha_PAO_HAc" if acid == "HAc" else "alpha_PAO_HPr_pH"
            rx.append(dict(
                name=f"{name}_transport_energy",
                description="Poly-P hydrolyzed for the pH-dependent VFA transport, per unit uptake times alpha(pH).",
                rate=f"{a} * ({rate})",
                stoichiometry={"XPP": -num(P_G / COD[acid]), "SPO4": "auto"},
                conserved_for=["P"]))
            if acid == "HPr":
                rx.append(dict(
                    name="PAO_propionate_glycogen_above_pH_7",
                    description="Less glycogen used per propionate above pH 7 (0.2 C-mol per pH unit); PHA follows by COD balance.",
                    rate=f"dGLY_PAO_HPr * max({{pH}} - 7, 0) * ({rate})",
                    stoichiometry={GLY: num(COD["GLY"] / COD["HPr"]), PR: -num(COD["GLY"] / COD["HPr"]), "SIC": "auto"},
                    conserved_for=["COD", "C"]))
        elif acid == "HAc":
            rx.append(dict(
                name=f"{name}_transport_energy",
                description="Glycogen used for the pH-dependent acetate transport (2 C-mol per alpha), its reducing power stored as PHA.",
                rate=f"alpha_GAO_HAc * ({rate})",
                stoichiometry={GLY: -2.0, AC: 2.0, "SIC": "auto"},
                conserved_for=["COD", "C"]))
    if pop == "PAO":
        rx.append(dict(name="PAO_anaerobic_maintenance", rate="m_ANA_PAO * theta_PAO_ana ** dT * [XPAO] * monod(f_PP, K_fPP) * anaerobic_PAO",
                       stoichiometry={"XPP": -1.0, "SPO4": "auto"}, conserved_for=["P"]))
    else:
        rx.append(dict(name=f"{pop}_anaerobic_maintenance",
                       description="Glycogen to propionyl-rich PHA (Zeng et al. 2003a, Eq. 21).",
                       rate=f"m_ANA_GAO * theta_GAO_ana ** dT * [{X}] * monod(f_GLY_{pop}, K_fGLY) * anaerobic_GAO",
                       stoichiometry={GLY: -1.0, PR: 1.0, "SIC": "auto"}, conserved_for=["COD", "C"]))
    return rx


# Where each population oxidizes its PHA. GAOs are given no anoxic processes:
# no source in hand supports GAO denitrification to N2 (Competibacter are
# reported to reduce nitrate mainly to nitrite, Defluviicoccus-type GAOs often
# not at all), and an anoxic GAO edge decided the A2O competition when they had
# one at the PAOs' factor. Anoxic GAOs are a sensitivity case (owner,
# 2026-11-29).
ZONES = dict(PAO=("aerobic", "anoxic"), GAOC=("aerobic",), GAOA=("aerobic",))


def oxidative_reactions(pop: str) -> tuple[list[dict], dict]:
    """Aerobic and anoxic PHA use, glycogen and poly-P storage and maintenance,
    per PHA pool, each with its pool's constant yields; and the expressions
    their rates share.

    The source takes stored glycogen and poly-P out of the biomass that PHA
    oxidation would make (Appendix 1): a storage process removes biomass and
    returns the oxygen (or nitrate) that making it would have used. Its rates
    (Appendix 6) are not tied to the PHA oxidation rate, so at low stores they
    can divert more biomass than PHA oxidation makes, and the population would
    release oxygen or nitrate. Storage takes its electrons from PHA (Zeng et
    al. 2003a, Eq. 24-25), so here, in each zone, the biomass storage diverts
    is capped at the biomass PHA oxidation makes: ``store_cap`` scales both
    storage rates down by the same factor where they would exceed it, and is
    1 wherever the source is physical.

    Parameters
    ----------
    pop : str
        ``"PAO"``, ``"GAOC"`` or ``"GAOA"``.

    Returns
    -------
    reactions : list of dict
        The population's oxidative processes.
    expressions : dict
        Their base rates (without the zone switch) and the storage caps.
    """
    s = POPS[pop]
    X, GLY = s["X"], s["GLY"]
    rx, e = [], {}
    is_pao = pop == "PAO"
    th = (lambda k: f"theta_PAO_{k} ** dT_capped") if is_pao else (lambda k: f"theta_GAO_{k} ** dT")
    k_nh4 = "KNH4_PAO" if is_pao else "KNH4_GAO"
    zones = ZONES[pop]
    supply = {zone: [] for zone in zones}
    demand = {zone: [] for zone in zones}
    for origin in ("AC", "PR"):
        pool = s[origin]
        c_pool = pool_cod(pool_composition(pop, origin))
        share = f"share_{origin}_{pop}"
        k_pha = f"k_PHA_PAO_{origin}" if is_pao else f"k_PHA_{pop}"
        k_gly = f"k_GLY_PAO_{origin}" if is_pao else f"k_GLY_{pop}"
        r_pha, r_gly, r_pp = f"r_PHA_{pop}_{origin}", f"r_GLY_{pop}_{origin}", f"r_PP_{origin}"
        # Base rates: g COD PHA, g COD glycogen, g P per m3 per d.
        e[r_pha] = f"{k_pha} * 24 * {num(c_pool)} * {th('PHA')} * pha_drive_{pop} * {share} * monod([SNH4], {k_nh4})"
        e[r_gly] = f"{k_gly} * 24 * 32.0 * {th('GLY')} * gly_drive_{pop} * {share}"
        if is_pao:
            e[r_pp] = f"k_PP_PAO_{origin} * 24 * 31.0 * {th('PP')} * pp_drive * {share}"
        for zone, delta in ((z, DELTA_AEROBIC if z == "aerobic" else DELTA_ANOXIC) for z in zones):
            y = pool_yields(pop, origin, delta)
            switch = f"{zone}_{switch_group(pop)}"
            zf = switch if zone == "aerobic" else f"etaNO3_BIOP * {switch}"
            cap = f"store_cap_{pop}_{zone}"
            cod = {pool: 1.0, X: 1.0, GLY: 1.0}

            def acceptor(known, zone=zone, cod=cod):
                """Return the zone's electron-acceptor coefficients for the ``known`` terms."""
                if zone == "aerobic":
                    return {"SO2": "auto"}
                return {"SNO3": anoxic_acceptor(known, cod), "SN2": "auto"}

            # PHA degradation: growth on the pool.
            x_grown = num(y["Y_SX"] * COD_X / c_pool)
            known = {pool: -1.0, X: x_grown}
            rx.append(dict(
                name=f"{pop}_{zone}_growth_on_PHA_{origin}",
                rate=f"{r_pha} * {zf}",
                stoichiometry={**known, **acceptor(known), "SNH4": "auto", "SPO4": "auto", "SIC": "auto"}))
            supply[zone].append(f"{x_grown} * {r_pha}")
            # Glycogen storage, diverting PHA from growth.
            x_gly = num(y["Y_SX"] / y["Y_SGLY"] * COD_X / COD["GLY"])
            known = {GLY: 1.0, X: -x_gly}
            rx.append(dict(
                name=f"{pop}_{zone}_glycogen_storage_{origin}",
                rate=f"{r_gly} * {zf} * {cap}",
                stoichiometry={**known, **acceptor(known), "SNH4": "auto", "SPO4": "auto", "SIC": "auto"}))
            demand[zone].append(f"{x_gly} * {r_gly}")
            if is_pao:
                # Poly-P storage, diverting PHA from growth.
                x_pp = num(y["Y_SX"] / y["Y_SPP"] * COD_X / P_G)
                known = {X: -x_pp}
                rx.append(dict(
                    name=f"PAO_{zone}_polyP_storage_{origin}",
                    rate=f"{r_pp} * {zf} * {cap}",
                    stoichiometry={"XPP": 1.0, **known, **acceptor(known), "SNH4": "auto", "SPO4": "auto", "SIC": "auto"}))
                demand[zone].append(f"{x_pp} * {r_pp}")
            # Maintenance: biomass oxidized at m_S Y_SX (rate: g COD biomass),
            # with the zone's delta and without the anoxic rate reduction,
            # which slows growth, not the maintenance demand (the TU Delft
            # model's anoxic maintenance, asm2d_tud mNO, is likewise
            # unreduced).
            m = num(m_s_per_atp(pop, origin, delta) * y["Y_SX"])
            known = {X: -1.0}
            th_m = f"theta_{'PAO' if is_pao else 'GAO'}_maint ** dT"
            rx.append(dict(
                name=f"{pop}_{zone}_maintenance_{origin}",
                rate=f"m_ATP_AER * {m} * {th_m} * {share} * [{X}] * {switch}",
                stoichiometry={**known, **acceptor(known), "SNH4": "auto", "SPO4": "auto", "SIC": "auto"}))
    for zone in zones:
        e[f"store_cap_{pop}_{zone}"] = (
            f"min(1, safe_div({' + '.join(supply[zone])}, {' + '.join(demand[zone])}))"
        )
    return rx, e


def decay_reactions(pop: str) -> list[dict]:
    """Death-regeneration without O2 and NO3, releasing the storage pools (decision 12).

    The biomass decays to slowly biodegradable and inert COD, the PHA pools
    lyse to acetate, glycogen to slowly biodegradable COD and poly-P to
    phosphate.

    Parameters
    ----------
    pop : {"PAO", "GAOC", "GAOA"}
        The population.

    Returns
    -------
    list of dict
        The reactions, as YAML mappings.
    """
    s = POPS[pop]
    rate = f"b_BIOP * theta_decay ** dT * anaerobic_{switch_group(pop)}"
    rx = [dict(name=f"decay_of_{pop}", rate=f"{rate} * [{s['X']}]",
               stoichiometry={s["X"]: -1.0, "XS": "1 - fXI", "XI": "fXI", "SNH4": "auto", "SPO4": "auto", "SIC": "auto"},
               conserved_for=["N", "C", "P"])]
    for origin in ("AC", "PR"):
        rx.append(dict(name=f"lysis_of_{s[origin]}", rate=f"{rate} * [{s[origin]}]",
                       stoichiometry={s[origin]: -1.0, "SA": 1.0, "SIC": "auto"}, conserved_for=["COD", "C"]))
    rx.append(dict(name=f"lysis_of_{s['GLY']}", rate=f"{rate} * [{s['GLY']}]",
                   stoichiometry={s["GLY"]: -1.0, "XS": 1.0, "SNH4": "auto", "SPO4": "auto", "SIC": "auto"},
                   conserved_for=["COD", "N", "C", "P"]))
    if pop == "PAO":
        rx.append(dict(name="lysis_of_XPP", rate=f"{rate} * [XPP]",
                       stoichiometry={"XPP": -1.0, "SPO4": "auto"}, conserved_for=["P"]))
    return rx


def build() -> dict:
    """The bio-P level's model file.

    Returns
    -------
    dict
        The YAML data: model metadata, conserved quantities, species,
        populations, parameters, expressions and reactions.
    """
    reactions, expr = core_overrides(), expressions()
    for pop in POPS:
        oxidative, shared = oxidative_reactions(pop)
        reactions += anaerobic_reactions(pop) + oxidative + decay_reactions(pop)
        expr.update(shared)
    return dict(
        model=dict(
            name="plantwide_bio_p",
            extends="plantwide_core.yaml",
            version="0.1",
            description=(
                "Bio-P level of the plant-wide model: plantwide_core plus phosphate, phosphorus "
                "contents and the PAO-GAO competition of Lopez-Vazquez et al. (2009), PAOs in the "
                "metabolic TU Delft form and two GAO groups. PHA is held in two pools per population "
                "by origin (acetate, propionate) with fixed compositions, so every yield is a "
                "constant; pH effects are carried in the rates. Only the PAOs denitrify; their anoxic processes use the "
                "TU Delft anoxic reduction (rates by etaNO3_BIOP, yields by an ATP/NADH ratio of "
                "0.928); PAOs and GAOs keep Lopez-Vazquez et al.'s maintenance and decay only without O2 and "
                "NO3. Generated by _make_plantwide_bio_p.py."
            ),
            references=[
                "Lopez-Vazquez, Oehmen, Hooijmans, Brdjanovic, Gijzen, Yuan & van Loosdrecht (2009). Modeling the PAO-GAO competition: effects of carbon source, pH and temperature. Water Res. 43(2), 450-462. doi:10.1016/j.watres.2008.10.032",
                "Smolders, van der Meij, van Loosdrecht & Heijnen (1994). Model of the anaerobic metabolism of the biological phosphorus removal process: stoichiometry and pH influence. Biotechnol. Bioeng. 43(6), 461-470.",
                "Filipe, Daigger & Grady (2001). Stoichiometry and kinetics of acetate uptake under anaerobic conditions by an enriched culture of phosphorus-accumulating organisms at different pHs. Biotechnol. Bioeng. 76(1), 32-43.",
                "Zeng, van Loosdrecht, Yuan & Keller (2003). Metabolic model for glycogen-accumulating organisms in anaerobic/aerobic activated sludge systems. Biotechnol. Bioeng. 81(1), 92-105. doi:10.1002/bit.10455",
                "Murnleitner, Kuba, van Loosdrecht & Heijnen (1997). An integrated metabolic model for the aerobic and denitrifying biological phosphorus removal. Biotechnol. Bioeng. 54(5), 434-450.",
                "Meijer, van Loosdrecht & Heijnen (2001). Metabolic modelling of full-scale biological nitrogen and phosphorus removing WWTP's. Water Res. 35(11), 2711-2723. doi:10.1016/S0043-1354(00)00567-4",
            ],
        ),
        conserved_for=["COD", "N", "C", "P"],
        species=species(),
        populations=populations(),
        parameters=parameters(),
        expressions=expr,
        reactions=reactions,
    )


def main() -> None:
    """Write ``plantwide_bio_p.yaml`` from ``build``, or check it with ``--check``."""
    sys.exit(write_or_check(build(), OUT, Path(__file__).name))


if __name__ == "__main__":
    main()
