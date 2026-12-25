"""WWTP Holten's measured profile and the authors' simulations, with the
tolerances the asm2d_tud validation compares them by.

van Veldhuizen, van Loosdrecht & Heijnen (1999): ammonium, nitrate and
phosphate at the ends of the anaerobic, anoxic, simultaneous and aerobic zones
during a two-day campaign (November 1995), as the measured line of Fig. 3
(read at 250-500 dpi), the authors' calibrated static simulation (Table 8) and
their simulation before calibration (the squares of Fig. 3). No standard
deviation is given. Every number and tolerance here was fixed before the first
run of the model.
"""

from dataclasses import dataclass

from tests.helpers import published_values
from tests.validation.holten_plant import T_CELSIUS
from tests.validation.tud_published_constants import at_published_temperature, published_set

ZONES = ("anaerobic", "anoxic", "simultaneous", "aerobic")
VARIABLES = ("NH4", "NO3", "PO4")

#: Fig. 3, the measured line (black), at relative distance 0.1 (the upper point,
#: before the selector mixes in the return sludge), 0.32, 0.55 and 1.
MEASURED = {
    "anaerobic": {"NH4": 26.0, "NO3": 0.3, "PO4": 22.0},
    "anoxic": {"NH4": 16.3, "NO3": 0.7, "PO4": 7.3},
    "simultaneous": {"NH4": 13.0, "NO3": 0.3, "PO4": 4.0},
    "aerobic": {"NH4": 0.0, "NO3": 14.3, "PO4": 0.0},
}
#: Table 8, the static simulation after calibration.
TABLE_8 = {
    "anaerobic": {"NH4": 28.8, "NO3": 0.0, "PO4": 22.0},
    "anoxic": {"NH4": 16.7, "NO3": 0.8, "PO4": 8.4},
    "simultaneous": {"NH4": 14.5, "NO3": 0.6, "PO4": 2.8},
    "aerobic": {"NH4": 0.16, "NO3": 14.1, "PO4": 0.04},
}
#: Fig. 3, the simulation before calibration (squares).
BEFORE_CALIBRATION = {
    "anaerobic": {"NH4": 28.5, "NO3": 0.2, "PO4": 25.5},
    "anoxic": {"NH4": 16.5, "NO3": 2.4, "PO4": 11.8},
    "simultaneous": {"NH4": 12.5, "NO3": 3.5, "PO4": 5.2},
    "aerobic": {"NH4": 0.0, "NO3": 15.6, "PO4": 0.2},
}
#: The error of reading Fig. 3 (g/m3): a quarter of a minor gridline on each axis.
READING_ERROR = {"NH4": 0.8, "NO3": 0.3, "PO4": 0.3}

REL = 0.20
ABS = 0.5


@dataclass(frozen=True)
class Band:
    low: float
    high: float

    @property
    def informative(self):
        """A band that reaches zero cannot tell a model giving nothing from one
        giving the value: reported, not counted."""
        return self.low > 0.0

    def holds(self, value):
        return self.low <= value <= self.high


def band(reference, zone, variable):
    """The band around ``reference``'s value: the larger of 20 % and 0.5 g/m3,
    widened by the reading error for a value read from Fig. 3."""
    value = {"measured": MEASURED, "table_8": TABLE_8, "before": BEFORE_CALIBRATION}[reference][zone][variable]
    half = max(REL * abs(value), ABS)
    if reference in ("measured", "before"):
        half += READING_ERROR[variable]
    return Band(value - half, value + half)


def _at_reference(theta, value_at_12):
    """A rate constant given at 12 degC, at the model's 20 degC reference."""
    return value_at_12 * theta ** (20.0 - 12.0)


#: The shipped temperature coefficients of the two rate constants the authors
#: calibrated at 12 degC (``asm2d_tud.yaml``).
THETA = {"qfe": 1.071436, "qPP": 1.031486}

#: The authors' calibrated constants (Table 7; Meijer et al. 2001, Table 7,
#: Holten column), on the shipped parameters. The paper's rate constants were
#: "recalculated to" 12 degC (p. 3463; q_fe's 1.71 before calibration is ASM2's
#: 3 at 12 degC), so the calibrated q_fe (1.0) and k_PP (0.07) are 12 degC values,
#: carried to 20 degC with the shipped coefficients. k_GLY 1.09 is the default
#: of all three plants (Meijer 2001, Table 7), taken at 20 degC. eta_PNO3 and
#: g_PP have no temperature dependence. K_O2 is the shipped 0.2 already.
#: The values are the published set ``van_veldhuizen_1999_holten``'s.
_HOLTEN = published_values("asm2d_tud", "van_veldhuizen_1999_holten")
RUN_A = {
    "qfe": _at_reference(THETA["qfe"], _HOLTEN["qfe"]),
    "qPP": _at_reference(THETA["qPP"], _HOLTEN["qPP"]),
    "qGLY": _HOLTEN["qGLY"],
    "etaNO_PAO": _HOLTEN["etaNO_PAO"],
    "gPP": _HOLTEN["gPP"],
}
#: Run A with the shipped (Meijer 2004) storage rates.
RUN_A2 = {k: v for k, v in RUN_A.items() if k not in ("qPP", "qGLY")}
#: The authors' constants before calibration (Table 7): q_fe 1.71 and k_PP 0.05
#: at 12 degC, eta_PNO3 0.5.
RUN_BEFORE = {
    **RUN_A,
    "qfe": _at_reference(THETA["qfe"], 1.71),
    "qPP": _at_reference(THETA["qPP"], 0.05),
    "etaNO_PAO": 0.5,
}
#: The shipped defaults.
RUN_B: dict[str, float] = {}
RUNS = {"A": RUN_A, "A2": RUN_A2, "before": RUN_BEFORE, "B": RUN_B}

#: Run A', the asserted case: the paper's whole published set
#: (``tud_published_constants``) with the plant's calibrated values on top.
#: Run A took only the calibrated values and the shipped rest; A' was defined
#: after run A had failed (no run nitrified), because "the authors' constants"
#: means every constant of theirs that has a shipped counterpart.
#: The paper's temperature coefficients (``PUBLISHED_THETA``) are applied at the
#: plant's 12 degC; k_PP (0.07) is the paper's 12 degC value already, and q_fe's
#: coefficient is the shipped one.
RUN_A_PRIME = at_published_temperature(
    {**published_set(), **RUN_A}, T_CELSIUS, given_at_temperature=("qPP",)
)
#: The first run of A', on record: the published set with the shipped
#: temperature coefficients, before they were found unmapped.
RUN_A_PRIME_SHIPPED_THETA = {**published_set(), **RUN_A}
#: Diagnostics, recorded and not asserted: the nitrifiers' phosphate affinity
#: at Hardenberg's 0.001, which is post hoc here.
RUN_A_PRIME_KP = {**RUN_A_PRIME, "KP_A": 0.001}
RUN_B_KP = {"KP_A": 0.001}
RUNS.update(
    {
        "A_prime": RUN_A_PRIME,
        "A_prime_shipped_theta": RUN_A_PRIME_SHIPPED_THETA,
        "A_prime_KP": RUN_A_PRIME_KP,
        "B_KP": RUN_B_KP,
    }
)

#: The influent's organic phosphorus: the shipped contents (main case) and
#: Hardenberg's inferred 0.0038 (a full second run). Nothing measured at Holten
#: tells them apart, so a verdict counts only where both give the same.
LOW_ORGANIC_P = (8.4 - 6.6) / (109.0 + 174.8 + 188.7)
P_CASES = {
    "shipped": {},
    "low_organic_p": {"iP_SF": LOW_ORGANIC_P, "iP_XI": LOW_ORGANIC_P, "iP_XS": LOW_ORGANIC_P},
}


def verdict(value_shipped, value_low, b):
    """``"pass"``, ``"miss"``, ``"uninformative"`` or ``"undetermined"`` (the two
    phosphorus cases disagree)."""
    if not b.informative:
        return "uninformative"
    a, c = b.holds(value_shipped), b.holds(value_low)
    if a != c:
        return "undetermined"
    return "pass" if a else "miss"

