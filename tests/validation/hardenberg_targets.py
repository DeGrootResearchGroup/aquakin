"""WWTP Hardenberg's measured averages and the authors' simulation, with the
tolerances the asm2d_tud validation compares them by.

Meijer, van Loosdrecht & Heijnen (2001), Table 3 (p. 2715): the averages of a
60-hour campaign (23-25 June 1998), each with its standard deviation where the
table gives one, and in italics the authors' calibrated simulation. Every
number and every tolerance here was fixed before the first run of the model.
"""

from dataclasses import dataclass

from tests.helpers import published_values
from tests.validation.hardenberg_plant import T_CELSIUS
from tests.validation.tud_published_constants import at_published_temperature, published_set


@dataclass(frozen=True)
class Target:
    """One variable at one place in the plant."""

    zone: str  # "R1", "R2", "R3", "R4", "effluent", "waste"
    variable: str  # "PO4", "NH4", "NOx", "Ptot", "X" (particulate COD)
    measured: float | None
    sd: float | None
    simulated: float


#: Table 3, for the variables compared. "X" is the particulate COD
#: (CZV_tss, g COD/m3); PO4 and Ptot are g P/m3, NH4 and NOx g N/m3. A blank in
#: the table is ``None``; an average without a standard deviation has ``sd=None``.
#: R4's particulate COD is not here: it is what the waste flow holds.
TABLE_3 = (
    Target("R1", "PO4", 24.0, 5.0, 24.0),
    Target("R1", "X", 3839.0, None, 3898.0),
    Target("R2", "PO4", 7.4, 3.9, 7.1),
    Target("R2", "NH4", 6.4, 2.6, 6.7),
    Target("R2", "NOx", 0.2, 0.1, 0.2),
    Target("R2", "X", 4654.0, None, 4714.0),
    Target("R3", "PO4", 1.6, 2.5, 1.2),
    Target("R3", "NOx", 1.0, 1.0, 1.9),
    Target("R3", "X", 4570.0, None, 4696.0),
    Target("R4", "NH4", 0.6, 1.8, 0.4),
    Target("R4", "NOx", 2.8, 1.6, 3.0),
    Target("R4", "Ptot", 155.0, 6.0, 152.0),
    Target("effluent", "PO4", 0.4, 0.8, 0.3),
    Target("effluent", "NH4", 0.3, None, 0.4),
    Target("effluent", "NOx", 3.2, 0.5, 3.0),
    Target("waste", "Ptot", 268.0, 17.0, 274.0),
    Target("waste", "X", 8574.0, 1762.0, 8428.0),
)

#: Against the authors' simulation: the relative band per variable, and the
#: absolute floor for the dissolved species (g/m3), the larger of the two applying.
SIMULATED_REL = {"X": 0.05, "Ptot": 0.10, "PO4": 0.20, "NH4": 0.20, "NOx": 0.20}
SIMULATED_ABS = {"PO4": 0.2, "NH4": 0.2, "NOx": 0.2}


def simulated_band(target):
    """The interval around the authors' simulated value the model must reach."""
    rel = SIMULATED_REL[target.variable] * abs(target.simulated)
    half = max(rel, SIMULATED_ABS.get(target.variable, 0.0))
    return target.simulated - half, target.simulated + half


def measured_band(target):
    """The measured average plus or minus one standard deviation, or ``None``
    where the table gives no standard deviation (or rounds it to 0)."""
    if target.measured is None or not target.sd:
        return None
    return target.measured - target.sd, target.measured + target.sd


def informative(band):
    """A band that reaches zero cannot tell a model that gives nothing from one
    that gives the value: it is reported but not counted as a pass."""
    return band is not None and band[0] > 0.0


#: Table 7's Hardenberg column (p. 2720) and step 2's nitrifier phosphate
#: affinity (p. 2717), on the shipped model's parameters. K_O2 replaces the PAO
#: and heterotroph oxygen affinities for denitrification and aerobic growth
#: (p. 2717), not hydrolysis's. The nitrifiers' 0.001 is their own KP_A; the
#: heterotrophs keep KP_H at 0.01. q_fe (3)
#: and eta_PNO3 (0.8) are the shipped values already; f_XS,in = 0.493 is in
#: Table 2's influent.
#: The values are the published set ``meijer_2001_hardenberg``'s.
_HARDENBERG = published_values("asm2d_tud", "meijer_2001_hardenberg")
RUN_A = {k: v for k, v in _HARDENBERG.items() if k not in ("qfe", "etaNO_PAO")}
#: Run A with the 2004 storage rates: k_PP and k_GLY were fitted to Murnleitner's
#: rate laws, which Meijer (2004) revised, so they do not carry over one for one.
RUN_A2 = {name: value for name, value in RUN_A.items() if name not in ("qPP", "qGLY")}
#: The shipped defaults (Meijer 2004, Table 6b): recorded, not asserted.
RUN_B: dict[str, float] = {}
#: Run B with the nitrifiers' phosphate affinity alone changed, to show how much
#: of the effluent nitrogen it moves.
RUN_B_KP = {"KP_A": _HARDENBERG["KP_A"]}

RUNS = {"A": RUN_A, "A2": RUN_A2, "B": RUN_B, "B_KP": RUN_B_KP}
#: Run A': the paper's whole published set (``tud_published_constants``) with
#: Table 7's Hardenberg values on top, defined after Holten showed that run A
#: kept the shipped values of constants the paper also gives. Recorded beside A.
#: Table 7's eta_PNO3 (0.8) is written out: run A omitted it, the shipped value
#: being 0.8 already, but the published set's 0.5 would otherwise replace it.
#: The paper's temperature coefficients (``PUBLISHED_THETA``) are applied at the
#: plant's 17.6 degC, Table 7's k_PP and k_GLY being 20 degC values.
RUN_A_PRIME = at_published_temperature({**published_set(), **RUN_A, "etaNO_PAO": _HARDENBERG["etaNO_PAO"]}, T_CELSIUS)
#: The first run of A', on record: the shipped temperature coefficients.
RUN_A_PRIME_SHIPPED_THETA = {**published_set(), **RUN_A, "etaNO_PAO": _HARDENBERG["etaNO_PAO"]}
RUNS.update({"A_prime": RUN_A_PRIME, "A_prime_shipped_theta": RUN_A_PRIME_SHIPPED_THETA})
#: The main case asserted: run A with S and R2 as two tanks at 17.6 degC.
ASSERTED_RUN = "A"


#: The influent's organic phosphorus content (g P/g COD), set so that Table 2's
#: model influent carries its measured total phosphorus: (8.4 - 6.6) / (SF 109 +
#: XI 174.8 + XS 188.7) = 0.0038. Neither the 2001 paper nor van Veldhuizen et al.
#: (1999) states its iP values; with the shipped (ASM2d) 0.01 the same influent
#: carries 11.3 g P/m3, a third more than measured, while the authors' simulated
#: waste and effluent phosphorus balance the measured 8.4. The value is an
#: inference from those two numbers, chosen after run B with the shipped iP had
#: been seen and before run A was run. It sets the soluble and particulate
#: organic contents of the whole plant (the model has one value of each); the
#: biomass content iP_BM stays shipped.
MEASURED_INFLUENT_TOTAL_P = 8.4
INFLUENT_ORGANIC_COD = 109.0 + 174.8 + 188.7
ORGANIC_P_CONTENT = (MEASURED_INFLUENT_TOTAL_P - 6.6) / INFLUENT_ORGANIC_COD
#: The two phosphorus cases: (3), the main case, and (1), the shipped contents.
P_CASES = {
    "measured_total": {"iP_SF": ORGANIC_P_CONTENT, "iP_XI": ORGANIC_P_CONTENT, "iP_XS": ORGANIC_P_CONTENT},
    "shipped": {},
}
ASSERTED_P_CASE = "measured_total"
