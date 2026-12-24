"""Write ``plantwide_nitrite.yaml``: the nitrite level of the plant-wide model.

It extends ``plantwide_bio_p`` with nitrite as an intermediate: two-step
nitrification by ammonia- and nitrite-oxidizing bacteria (replacing the
core's one-step nitrifiers), anammox, and two-step denitrification by every
group that reduces nitrate. The design and the owner's decisions (17-20) are in
``.claude/notes/plantwide-model-design.md``, *The nitrite level*. Run from
this directory: ``python _make_plantwide_nitrite.py``. The YAML is never
edited by hand: change this script and run it (``--check`` compares instead
of writing, as the tests do).

The level is generated because the two-step reduction rewrites every inherited
process that consumes nitrate (the heterotrophs' and the PAOs' anoxic
processes; GAOs do not denitrify, decision 23): each becomes a pair, one
reducing nitrate to nitrite and one nitrite to N2, with the same rate law on
its own switch and the same electrons per unit of substrate. The pair's
capacity is Hiatt & Grady's two steps, not the one process's: in balance it
runs at 0.875 of the one-step rate (the design note, *Two-step reduction*).
The PAOs' anoxic maintenance is the exception: its pair keeps the full rate.
The inherited
processes are read from the core and bio-P files, merged as ``extends:``
merges them.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
import yaml
from _generated import write_or_check
from _make_plantwide_bio_p import num

from aquakin.schema.inheritance import merge_spec, pop_inheritance_keys

HERE = Path(__file__).resolve().parent
CORE = HERE / "plantwide_core.yaml"
BIO_P = HERE / "plantwide_bio_p.yaml"
OUT = HERE / "plantwide_nitrite.yaml"

# Electrons accepted per g N, as g COD: NO3 -> N2 (5 e), NO3 -> NO2 (2 e),
# NO2 -> N2 (3 e). A process's nitrate coefficient c (to N2) carries
# c * 40/14 g COD of electrons, so the same electrons reduce c * 5/2 g N of
# nitrate to nitrite, or c * 5/3 g N of nitrite to N2.
TO_NO2 = (40.0 / 14.0) / (16.0 / 14.0)
FROM_NO2 = (40.0 / 14.0) / (24.0 / 14.0)
# COD content of nitrite-N relative to ammonium, as for nitrate (-64/14): the
# oxygen its 6 electrons (ammonium to nitrite) took, negative.
NO2_COD = -48.0 / 14.0

# The anoxic switch in a rate, with its group's suffix (none: heterotrophs).
ANOXIC = re.compile(r"\banoxic(_[A-Z]+)?\b")
# The PAOs' anoxic maintenance, one process per PHA pool: the full rate, not
# the denitrification steps' capacities.
ANOXIC_MAINTENANCE = {"PAO_anoxic_maintenance_AC", "PAO_anoxic_maintenance_PR"}
# Suffix of each group's switches to the suffix of its constants: every group,
# and those that reduce nitrate.
SWITCHES = {"": "H", "_HYD": "HYD", "_PAO": "PAO", "_GAO": "GAO"}
DENITRIFIERS = {"": "H", "_PAO": "PAO"}
# The balances the bio-P level closes in every reaction (its model-level list).
CONSERVED = ["COD", "N", "C", "P"]


def merged_bio_p() -> dict:
    """The bio-P level as ``extends:`` resolves it.

    The core with the bio-P file merged onto it.

    Returns
    -------
    dict
        The merged model data.
    """
    core = yaml.safe_load(CORE.read_text())
    bio_p = yaml.safe_load(BIO_P.read_text())
    pop_inheritance_keys(bio_p, BIO_P.name)
    return merge_spec(core, bio_p, source=BIO_P.name)


def _scaled(coefficient, factor: float):
    """``factor`` times a stoichiometric coefficient, a number or an expression.

    Parameters
    ----------
    coefficient : float or str
        The coefficient, a number or an expression.
    factor : float
        The factor.

    Returns
    -------
    float or str
        The scaled number, or the expression ``"factor * (coefficient)"``.
    """
    if isinstance(coefficient, (int, float)):
        return num(factor * coefficient)
    return f"{num(factor)} * ({coefficient})"


def nitrate_consumers(reactions: list[dict]) -> list[dict]:
    """The inherited processes that reduce nitrate under the anoxic switch.

    Parameters
    ----------
    reactions : list of dict
        The merged model's reactions.

    Returns
    -------
    list of dict
        Those whose rate uses ``anoxic`` and whose ``SNO3`` coefficient is
        given (not ``auto``).
    """
    return [
        r
        for r in reactions
        if ANOXIC.search(str(r.get("rate", "")))
        and r.get("stoichiometry", {}).get("SNO3") not in (None, "auto")
    ]


def two_step(reaction: dict) -> list[dict]:
    """The pair replacing a nitrate-consuming process: NO3 -> NO2, then NO2 -> N2.

    Both keep the process's rate law, each on its own switch, and accept the
    same electrons per unit of rate. A denitrifying process runs each step at
    its share of the step capacities (``f_NO3_NO2``, ``f_NO2_N2``).
    Maintenance is a demand rather than a capacity, so its pair together runs
    at the full anoxic rate, shared by the acceptors' concentrations (decision
    29).

    Parameters
    ----------
    reaction : dict
        The process, with a numeric or expression ``SNO3`` coefficient.

    Returns
    -------
    list of dict
        The nitrate-to-nitrite and the nitrite-to-N2 reactions.
    """
    stoich = dict(reaction["stoichiometry"])
    c = stoich.pop("SNO3")
    stoich.pop("SN2", None)
    rate = str(reaction["rate"])
    conserved = reaction.get("conserved_for", CONSERVED)
    if reaction["name"] in ANOXIC_MAINTENANCE:
        on_no3, on_no2 = r"anoxic_on_NO3\1", r"anoxic_on_NO2\1"
    else:
        on_no3, on_no2 = r"f_NO3_NO2 * anoxic_NO3\1", r"f_NO2_N2 * anoxic_NO2\1"
    first = dict(
        name=f"{reaction['name']}_NO3_NO2",
        rate=ANOXIC.sub(on_no3, rate),
        stoichiometry={**stoich, "SNO3": _scaled(c, TO_NO2), "SNO2": _scaled(c, -TO_NO2)},
        # The nitrate and nitrite coefficients carry the electrons, so COD
        # closes by construction; the rest close on their auto species.
        conserved_for=[q for q in conserved if q != "COD"],
    )
    second = dict(
        name=f"{reaction['name']}_NO2_N2",
        rate=ANOXIC.sub(on_no2, rate),
        stoichiometry={**stoich, "SNO2": _scaled(c, FROM_NO2), "SN2": "auto"},
        conserved_for=list(conserved),
    )
    return [first, second]


def nitrifier_composition(base: dict) -> dict:
    """The one-step nitrifiers' composition in the merged ``base`` model (the
    core's biomass, with the bio-P level's phosphorus): every new group takes it.

    Parameters
    ----------
    base : dict
        The merged bio-P model data.

    Returns
    -------
    dict
        ``{component: content per g COD}`` of ``XAUT``.
    """
    return next(s for s in base["species"] if s["name"] == "XAUT")["composition"]


def species(base: dict) -> list[dict]:
    """Nitrite and the three new groups.

    The groups take the one-step nitrifiers' composition
    (``nitrifier_composition``).

    Parameters
    ----------
    base : dict
        The merged bio-P model data.

    Returns
    -------
    list of dict
        The species, as YAML mappings: nitrate's new description, nitrite,
        and the AOB, NOB and anammox biomass.
    """
    biomass = nitrifier_composition(base)

    def group(name, text):
        """Return a biomass species entry ``name`` described by ``text``, with the nitrifiers' composition."""
        return dict(
            name=name,
            phase="particulate",
            units="g_COD/m3",
            default_concentration=50.0,
            description=text,
            composition=dict(biomass),
        )
    return [
        dict(name="SNO3", phase="soluble", description="Nitrate nitrogen"),
        dict(
            name="SNO2",
            phase="soluble",
            units="g_N/m3",
            default_concentration=0.1,
            description="Nitrite nitrogen",
            composition={"COD": num(NO2_COD), "N": 1.0},
            nitrogen_form="oxidized",
        ),
        group("XAOB", "Ammonia-oxidizing bacteria (NH4 to NO2)"),
        group("XNOB", "Nitrite-oxidizing bacteria (NO2 to NO3)"),
        {**group("XAMX", "Anaerobic ammonium-oxidizing bacteria (anammox)"), "default_concentration": 10.0},
    ]


def populations() -> list[dict]:
    """The three groups that replace the one-step nitrifiers' population.

    Returns
    -------
    list of dict
        The ``populations:`` entries: each group's biomass, the nitrogen it
        grows on and the oxidized nitrogen it may produce.
    """
    return [
        dict(name="AOB", biomass="XAOB", substrates=["SNH4"], may_produce=["SNO2"],
             description="Ammonia-oxidizing bacteria"),
        dict(name="NOB", biomass="XNOB", substrates=["SNO2"], may_produce=["SNO3"],
             description="Nitrite-oxidizing bacteria"),
        dict(name="AMX", biomass="XAMX", substrates=["SNH4", "SNO2"], may_produce=["SNO3"],
             description="Anammox bacteria"),
    ]


# Net growth (growth minus decay) of AOB and NOB on municipal pilot sludge,
# measured between 5 and 25 C: exp(k (T - 20)) (Kaelin et al. 2009).
KAELIN_NET_AOB, KAELIN_NET_NOB = 0.120, 0.078


def growth_theta(mu20: float, b20: float, b_theta: float, net_k: float) -> float:
    """The growth theta that makes net growth follow Kaelin et al.'s measurement.

    Net growth ``mu - b`` follows Kaelin et al.'s measured
    ``exp(net_k (T - 20))`` between 10 and 25 C (least squares in log), with
    decay on its own measured theta.

    Kaelin et al. measured the temperature dependence of net growth; decay
    depends weakly on temperature (Friedrich et al. 2017), so growth carries
    the rest. The result keeps their order: above about 19 C AOB outgrow NOB,
    below it NOB outgrow AOB, as Hellinga et al. (1998, 1999) describe.

    Parameters
    ----------
    mu20 : float
        Maximum growth rate at 20 C, 1/d.
    b20 : float
        Decay rate at 20 C, 1/d.
    b_theta : float
        Temperature coefficient of decay, per C.
    net_k : float
        Kaelin et al.'s net growth exponent, per C.

    Returns
    -------
    float
        The growth temperature coefficient, per C.
    """
    d = np.arange(-10.0, 5.5, 1.0)
    mu = (mu20 - b20) * np.exp(net_k * d) + b20 * b_theta**d
    return num(math.exp(np.polyfit(d, np.log(mu / mu20), 1)[0]))


def parameters() -> dict:
    """The nitrite level's parameters.

    Returns
    -------
    dict of str to dict
        Each parameter's YAML entry: ``value`` and ``units``, and where given
        its ``bounds`` and ``transform``, its ``temperature`` correction and its
        ``reference``.
    """
    p = {}

    def add(name, value, units, bounds=None, theta=None, transform="positive_log", ref_T=293.15, reference=None):
        """Record parameter ``name`` in ``p``; returns nothing."""
        entry = dict(value=value, units=units)
        if bounds is not None:
            entry.update(bounds=list(bounds), transform=transform)
        if theta is not None:
            entry["temperature"] = dict(theta=theta, ref_T=ref_T)
        if reference is not None:
            entry["reference"] = reference
        p[name] = entry

    # Two-step denitrification (decision 18). Hiatt & Grady (2008) give each
    # heterotroph reduction step its own anoxic growth factor, relative to the
    # aerobic maximum: 0.28 for nitrate to nitrite and 0.16 for nitrite to NO,
    # the slowest of the three steps to N2 (0.16, 0.35, 0.35, one electron
    # each). Nitrite to N2 here is those three steps lumped at the slowest
    # one's capacity, 3 * 0.16 = 0.48. Every inherited process keeps its own
    # anoxic factor (the heterotrophs' ASM2d 0.8) and takes these as fractions
    # of it: 0.28 / 0.8 and 0.48 / 0.8.
    add("f_NO3_NO2", 0.35, "-", bounds=(0.05, 1.0), transform="logit")
    add("f_NO2_N2", 0.6, "-", bounds=(0.05, 1.0), transform="logit")
    # Heterotroph nitrite half-saturation below the NOB's: Latimer et al.
    # (2009) found that heterotroph values above the NOB's let nitrite cycle
    # back to nitrate and over-predict a full-scale plant's effluent N; the
    # revised 0.05 (with NOB 0.1) matched it more closely, though total N was
    # still over-predicted. A calibration, not a measurement.
    add("KNO2_H", 0.05, "g_N/m3", bounds=(0.005, 2.0))
    add("KNO2_PAO", 0.05, "g_N/m3", bounds=(0.005, 2.0),
        reference="Our choice: the heterotrophs' value (Latimer et al. 2009)")
    # Nitrifiers (decision 17), at 20 C, on total ammonium and total nitrite.
    # AOB are inhibited by free nitrous acid only, 0.2 g HNO2-N/m3: Hellinga et
    # al. (1998) found no ammonia inhibition of AOB up to 6000 g NH4-N/m3 at
    # pH 7 and 40 C. NOB are inhibited by free ammonia and free nitrous acid
    # (Hiatt & Grady 2008's constants, as N). Oxygen half-saturations are apparent
    # floc values, measured together on conventional activated sludge at 20 C
    # (Daebel et al. 2007): a model without diffusion takes apparent values,
    # for which AOB's exceeds NOB's (Picioreanu et al. 2016).
    # AOB growth and decay are a pair: the WERF growth rate 0.9 1/d (0.80-1.0
    # over several plants and methods) with the decay 0.17 1/d it was derived
    # with (Jones et al. 2005); decay theta 1.029 (WERF, as tabulated by
    # Friedrich et al. 2017). Ammonium half-saturation from batch tests on
    # full-scale sludge (Mannucci et al. 2020, set A, 0.6): their recommended
    # 0.4 (set B) was fitted to plant effluent together with its own growth
    # and decay (0.72, 0.25), which this level does not use, so it is not
    # taken alone. NOB decay is the measured loss
    # of NOB activity, 0.089 1/d with theta 1.036 (Friedrich et al. 2017); NOB
    # growth is Hiatt & Grady's (2008); NOB nitrite half-saturation the middle
    # of Mehrani et al.'s (2021) measured 0.06-0.14 g N/m3. Growth thetas: see
    # growth_theta.
    aob_theta = growth_theta(0.9, 0.17, 1.029, KAELIN_NET_AOB)
    nob_theta = growth_theta(0.78, 0.089, 1.036, KAELIN_NET_NOB)
    add("muAOB", 0.9, "1/d", bounds=(0.2, 3.0), theta=aob_theta)
    add("bAOB", 0.17, "1/d", bounds=(0.02, 0.5), theta=1.029)
    add("KNH4_AOB", 0.6, "g_N/m3", bounds=(0.05, 5.0))
    add("KI_FNA_AOB", 0.2, "g_N/m3", bounds=(0.02, 2.0))
    add("KO2_AOB", 0.65, "g_O2/m3", bounds=(0.05, 2.0))
    add("YAOB", 0.18, "g_COD/g_N", bounds=(0.05, 0.4))
    add("muNOB", 0.78, "1/d", bounds=(0.1, 3.0), theta=nob_theta)
    add("bNOB", 0.089, "1/d", bounds=(0.02, 0.5), theta=1.036)
    add("KNO2_NOB", 0.1, "g_N/m3", bounds=(0.01, 2.0))
    add("KI_FNA_NOB", 0.04, "g_N/m3", bounds=(0.004, 0.4))
    add("KI_FA_NOB", 0.2, "g_N/m3", bounds=(0.02, 2.0))
    add("KO2_NOB", 0.23, "g_O2/m3", bounds=(0.02, 2.0))
    add("YNOB", 0.06, "g_COD/g_N", bounds=(0.02, 0.3))
    # Temperature in the free-nitrous-acid equilibrium (Anthonisen et al.
    # 1976): Ka = exp(-2300/T). Free ammonia is the core's (T_FA).
    add("T_FNA", 2300.0, "K")
    # Anammox: Hao et al.'s (2002) 0.072 1/d at 30 C (their Table AIII cites
    # Strous et al. 1998, who report 0.065 1/d at 32-33 C, as Hao et al.'s own
    # text does); decay 0.003 1/d is Hao et al.'s assumption, and putting the
    # growth theta on decay too has no source. The activation energy of 70 kJ/mol (Strous et al. 1999) gives
    # theta = exp(70000 / 8.314 * (1/293.15 - 1/303.15) / 10) between 20 and 30 C.
    amx_theta = num(math.exp(70000.0 / 8.314 * (1.0 / 293.15 - 1.0 / 303.15) / 10.0))
    add("muAMX", 0.072, "1/d", bounds=(0.01, 0.3), theta=amx_theta, ref_T=303.15)
    add("bAMX", 0.003, "1/d", bounds=(0.0003, 0.03), theta=amx_theta, ref_T=303.15)
    add("KNH4_AMX", 0.07, "g_N/m3", bounds=(0.01, 1.0))
    add("KNO2_AMX", 0.05, "g_N/m3", bounds=(0.01, 1.0))
    add("KI_O2_AMX", 0.01, "g_O2/m3", bounds=(0.001, 0.2))
    # Strous et al. (1998): mol NO2 consumed and NO3 made per mol NH4 oxidized.
    add("Y_AMX_NO2", 1.32, "-", bounds=(1.1, 1.6))
    add("Y_AMX_NO3", 0.26, "-", bounds=(0.1, 0.4))
    # Decay of the autotrophs with nitrite or nitrate, relative to aerobic:
    # Hao et al. (2002), after Koch et al. (2000); Munz et al. (2011) measured
    # 0.57 (AOB) and 0.45 (NOB) on aerobically grown sludge. Without either,
    # AOB and NOB use the core's eta_b_AN_AUT (Siegrist et al. 1999), and
    # anammox, which they did not measure, its own factor.
    add("eta_b_NOX_AUT", 0.5, "-", bounds=(0.05, 1.0), transform="logit",
        reference="Siegrist et al. (1999), Table 1 (nitrifiers at 20 C: 0.10 against 0.21 1/d); Koch et al. (2000), Table 3 (0.10 against 0.20); Hao et al. (2002)")
    add("eta_b_AN_AMX", 0.25, "-", bounds=(0.05, 1.0), transform="logit",
        reference="Our choice: the heterotrophs' value; no source measured anammox decay without oxygen or nitrate")
    # Phosphate affinity of each autotroph's growth, apart from the
    # heterotrophs' KP_H (equal by default). Where bio-P takes phosphate to
    # about 0.01 g P/m3 the nitrifiers are phosphate-limited and can wash out;
    # Meijer et al. (2001, calibration step 2) lowered the nitrifiers' constant
    # alone to 0.001. The sources give one value for the nitrifiers as a whole;
    # none gives anammox one.
    nitrifier = (
        "Henze et al. (2000), IWA Scientific and Technical Report No. 9, Table 4.3 "
        "(nitrifying organisms' K_P), taken for the {}"
    )
    for group, source in (
        ("AOB", nitrifier.format("AOB")),
        ("NOB", nitrifier.format("NOB")),
        ("AMX", "Our choice: the nitrifiers' value (Henze et al. 2000, Table 4.3); no source gives one for anammox"),
    ):
        add(f"KP_{group}", 0.01, "g_P/m3", bounds=(0.0001, 1.0), reference=source)
    return p


def expressions() -> dict:
    """The nitrite level's named expressions.

    The switches for each reduction step, the redefined anoxic and anaerobic
    switches, the autotrophs' decay switch, and free ammonia and free nitrous
    acid.

    Returns
    -------
    dict of str to str
        Expression name to expression text.
    """
    return {
        # Each reduction step on its own acceptor, as Hiatt & Grady (2008):
        # the steps run side by side, neither inhibits the other.
        # The heterotrophs' and the PAOs', on their own constants.
        **{f"anoxic_NO3{s}": f"monod_inh([SO2], KO2_{g}) * monod([SNO3], KNO3_{g})" for s, g in DENITRIFIERS.items()},
        **{f"anoxic_NO2{s}": f"monod_inh([SO2], KO2_{g}) * monod([SNO2], KNO2_{g})" for s, g in DENITRIFIERS.items()},
        # The switches of the processes that do not reduce nitrogen (hydrolysis,
        # decay, fermentation, anaerobic storage) see nitrate and nitrite
        # together; aerobic + anoxic + anaerobic stays 1, and without nitrite
        # every switch is the core's and the bio-P level's.
        **{f"anoxic{s}": f"monod_inh([SO2], KO2_{g}) * monod([SNO3] + [SNO2], KNO3_{g})"
           for s, g in SWITCHES.items() if g != "GAO"},
        **{f"anaerobic{s}": f"monod_inh([SO2], KO2_{g}) * monod_inh([SNO3] + [SNO2], KNO3_{g})"
           for s, g in SWITCHES.items()},
        # The PAOs' anoxic switch split between nitrate and nitrite in
        # proportion to their concentrations: the two sum to anoxic_PAO.
        # Written without the ratio, so it is smooth where both are zero.
        **{f"anoxic_on_{x}_PAO": f"monod_inh([SO2], KO2_PAO) * [S{x}] / (KNO3_PAO + [SNO3] + [SNO2])"
           for x in ("NO3", "NO2")},
        "anaerobic_only": "monod_inh([SO2], KI_O2_AN) * monod_inh([SNO3] + [SNO2], KI_NO3_AN)",
        "decay_switch_AUT": "aerobic + eta_b_NOX_AUT * anoxic + eta_b_AN_AUT * anaerobic",
        "decay_switch_AMX": "aerobic + eta_b_NOX_AUT * anoxic + eta_b_AN_AMX * anaerobic",
        # Free nitrous acid, as N (Anthonisen et al. 1976, in the form of
        # Hiatt & Grady 2008); free ammonia is the core's.
        "free_nitrous_acid": "[SNO2] / (exp(-T_FNA / {T}) * 10 ** {pH})",
    }


def autotroph_reactions(n_biomass: float) -> list[dict]:
    """Growth and decay of AOB, NOB and anammox.

    Parameters
    ----------
    n_biomass : float
        The new groups' biomass N content, g N/g COD.

    Returns
    -------
    list of dict
        The reactions, as YAML mappings.
    """
    closures = {"SO2": "auto", "SNH4": "auto", "SIC": "auto", "SPO4": "auto"}
    # Anammox per unit biomass COD (the Strous stoichiometry with the biomass's
    # N content): nitrite consumed and nitrate made; ammonium and N2 close the
    # N and COD balances.
    amx = f"(3 * {num(n_biomass)} * 16 + 2 * 14) / 16 / (5 * Y_AMX_NO3 + 3 - 3 * Y_AMX_NO2)"

    def decay(group, b, switch="decay_switch_AUT"):
        """Return the decay reaction of ``group`` with rate constant ``b`` and its switch."""
        return dict(
            name=f"decay_of_{group}",
            rate=f"{b} * {switch} * [{group}]",
            stoichiometry={group: -1.0, "XS": "1 - fXI", "XI": "fXI", "SNH4": "auto", "SIC": "auto", "SPO4": "auto"},
            conserved_for=["N", "C", "P"],
        )

    return [
        dict(
            name="growth_of_AOB",
            description="Nitritation: ammonium to nitrite.",
            rate=(
                "muAOB * monod([SNH4], KNH4_AOB) * monod([SO2], KO2_AOB) "
                "* monod_inh(free_nitrous_acid, KI_FNA_AOB) "
                "* monod([SPO4], KP_AOB) * [XAOB]"
            ),
            stoichiometry={"XAOB": 1.0, "SNO2": "1 / YAOB", **closures},
        ),
        dict(
            name="growth_of_NOB",
            description="Nitratation: nitrite to nitrate.",
            rate=(
                "muNOB * monod([SNO2], KNO2_NOB) * monod([SO2], KO2_NOB) "
                "* monod_inh(free_nitrous_acid, KI_FNA_NOB) * monod_inh(free_ammonia, KI_FA_NOB) "
                "* monod([SNH4], KNH4_H) "
                "* monod([SPO4], KP_NOB) * [XNOB]"
            ),
            stoichiometry={"XNOB": 1.0, "SNO2": "-1 / YNOB", "SNO3": "1 / YNOB", **closures},
        ),
        dict(
            name="growth_of_anammox",
            description="Anaerobic ammonium oxidation with nitrite, part of the nitrite to nitrate.",
            rate=(
                "muAMX * monod([SNH4], KNH4_AMX) * monod([SNO2], KNO2_AMX) * monod_inh([SO2], KI_O2_AMX) "
                "* monod([SPO4], KP_AMX) * [XAMX]"
            ),
            stoichiometry={
                "XAMX": 1.0,
                "SNO2": f"-Y_AMX_NO2 * {amx}",
                "SNO3": f"Y_AMX_NO3 * {amx}",
                "SNH4": "auto",
                "SN2": "auto",
                "SIC": "auto",
                "SPO4": "auto",
            },
        ),
        decay("XAOB", "bAOB"),
        decay("XNOB", "bNOB"),
        decay("XAMX", "bAMX", "decay_switch_AMX"),
    ]


def build() -> dict:
    """The nitrite level's model file.

    Returns
    -------
    dict
        The YAML data: model metadata, species, populations, parameters,
        expressions, reactions, and the one-step nitrifiers (their species,
        population, processes and parameters) and the replaced nitrate
        consumers to remove.
    """
    base = merged_bio_p()
    consumers = nitrate_consumers(base["reactions"])
    reactions = autotroph_reactions(nitrifier_composition(base)["N"])
    for r in consumers:
        reactions += two_step(r)
    one_step = ["growth_of_nitrifiers", "decay_of_nitrifiers"]
    return dict(
        model=dict(
            name="plantwide_nitrite",
            extends="plantwide_bio_p.yaml",
            version="0.1",
            description=(
                "Nitrite level of the plant-wide model: plantwide_bio_p with nitrite as an "
                "intermediate. Ammonia- and nitrite-oxidizing bacteria replace the one-step "
                "nitrifiers, growing on ammonium and nitrite, AOB inhibited by free nitrous acid "
                "(Hellinga et al. 1998), NOB by free ammonia and free nitrous acid (Hiatt & Grady 2008), with oxygen affinities measured on activated "
                "sludge (Daebel et al. 2007), AOB growth and decay from WERF measurements (Jones et al. "
                "2005; Friedrich et al. 2017), growth temperature dependence fitted to the net growth Kaelin et al. (2009) measured; anammox oxidizes ammonium with nitrite, with the kinetics of "
                "Hao et al. (2002) and the stoichiometry of Strous et al. (1998); and every group "
                "that reduces nitrate (heterotrophs and PAOs) does it in two steps, "
                "nitrate to nitrite and nitrite to N2, at the step capacities of Hiatt & Grady (2008). "
                "Generated by _make_plantwide_nitrite.py."
            ),
            references=[
                "Hiatt & Grady (2008). An updated process model for carbon oxidation, nitrification, and denitrification. Water Environ. Res. 80(11), 2145-2156. doi:10.2175/106143008X304776",
                "Hao, Heijnen & van Loosdrecht (2002). Sensitivity analysis of a biofilm model describing a one-stage completely autotrophic nitrogen removal (CANON) process. Biotechnol. Bioeng. 77(3), 266-277. doi:10.1002/bit.10105",
                "Strous, Heijnen, Kuenen & Jetten (1998). The sequencing batch reactor as a powerful tool for the study of slowly growing anaerobic ammonium-oxidizing microorganisms. Appl. Microbiol. Biotechnol. 50(5), 589-596.",
                "Strous, Kuenen & Jetten (1999). Key physiology of anaerobic ammonium oxidation. Appl. Environ. Microbiol. 65(7), 3248-3250.",
                "Daebel, Manser & Gujer (2007). Exploring temporal variations of oxygen saturation constants of nitrifying bacteria. Water Res. 41(5), 1094-1102. doi:10.1016/j.watres.2006.11.011",
                "Picioreanu, Perez & van Loosdrecht (2016). Impact of cell cluster size on apparent half-saturation coefficients for oxygen in nitrifying sludge and biofilms. Water Res. 106, 371-382. doi:10.1016/j.watres.2016.10.017",
                "Mehrani, Lu, Kowal, Sobotka & Makinia (2021). Incorporation of the complete ammonia oxidation (comammox) process for modeling nitrification in suspended growth wastewater treatment systems. J. Environ. Manage. 297, 113223. doi:10.1016/j.jenvman.2021.113223",
                "Jones, Bye & Dold (2005). Nitrification parameter measurement for plant design: experience and experimental issues with new methods. Water Sci. Technol. 52(10-11), 461-468. doi:10.2166/wst.2005.0724",
                "Friedrich, Jimenez, Pruden, Miller, Metch & Takacs (2017). Rethinking growth and decay kinetics in activated sludge - towards a new adaptive kinetics approach. Water Sci. Technol. 75(3), 501-506. doi:10.2166/wst.2016.439",
                "Latimer, Pitt, Dold, Takacs & Lynch (2009). Kinetic parameters for modeling two-step nitrification and denitrification: a case study. Water Sci. Technol. 59(4), 631-638. doi:10.2166/wst.2009.593",
                "Kaelin, Manser, Rieger, Eugster, Rottermann & Siegrist (2009). Extension of ASM3 for two-step nitrification and denitrification and its calibration and validation with batch tests and pilot scale data. Water Res. 43(6), 1680-1692. doi:10.1016/j.watres.2008.12.039",
                "Hellinga, Schellen, Mulder, van Loosdrecht & Heijnen (1998). The SHARON process: an innovative method for nitrogen removal from ammonium-rich waste water. Water Sci. Technol. 37(9), 135-142. doi:10.1016/S0273-1223(98)00281-9",
                "Mannucci, Caretti, Ducci, Lubello, Gori, Coppini & Munz (2020). Ammonia oxidizing bacteria (AOB) kinetic parameters estimated using the actual maximum ammonia oxidation rate. Int. Biodeterior. Biodegrad. 147, 104876. doi:10.1016/j.ibiod.2019.104876",
                "Munz, Lubello & Oleszkiewicz (2011). Factors affecting the growth rates of ammonium and nitrite oxidizing bacteria. Chemosphere 83(5), 720-725. doi:10.1016/j.chemosphere.2011.01.058",
                "Anthonisen, Loehr, Prakasam & Srinath (1976). Inhibition of nitrification by ammonia and nitrous acid. J. Water Pollut. Control Fed. 48(5), 835-852.",
            ],
        ),
        species=species(base),
        populations=populations(),
        parameters=parameters(),
        expressions=expressions(),
        reactions=reactions,
        remove=dict(
            species=["XAUT"],
            populations=["AUT"],
            reactions=one_step + [r["name"] for r in consumers],
            parameters=["muAUT", "bAUT", "KO2_AUT", "KNH4_AUT", "KP_AUT", "YAUT"],
        ),
    )


def main() -> None:
    """Write ``plantwide_nitrite.yaml`` from ``build``, or check it with ``--check``."""
    sys.exit(write_or_check(build(), OUT, Path(__file__).name))


if __name__ == "__main__":
    main()
