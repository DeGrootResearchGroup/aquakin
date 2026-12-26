"""ASM1 as a SumoSlang model workbook, every cell written by hand.

The matrix and the 20 degC constants are those of Henze et al. (1987), typed here
from the published tables and laid out as *The Book of SumoSlang* describes, with
no use of aquakin's exporter or of its ASM1 model file. It is the check on the
exporter: if SUMO reads this workbook and gives the numbers in
``INSTRUCTIONS.md``, the format is understood, and any other result from the
exported workbook is the exporter's fault.

``make_asm1_kit.py`` writes it into the folder to copy into SUMO.
"""

from aquakin.utils.xlsx import Header

# symbol, name, influent, initial, unit, particle size
COMPONENTS = [
    ("SI", "Soluble inert organic matter", 30, 30, "g COD.m-3", "S"),
    ("SS", "Readily biodegradable substrate", 69.5, 60, "g COD.m-3", "S"),
    ("XI", "Particulate inert organic matter", 51.2, 25, "g COD.m-3", "X"),
    ("XS", "Slowly biodegradable substrate", 202.32, 200, "g COD.m-3", "X"),
    ("XB_H", "Active heterotrophic biomass", 28.17, 500, "g COD.m-3", "X"),
    ("XB_A", "Active autotrophic biomass", 0, 100, "g COD.m-3", "X"),
    ("XP", "Particulate products of biomass decay", 0, 50, "g COD.m-3", "X"),
    ("SO", "Oxygen", 0, 2, "g O2.m-3", "S"),
    ("SNO", "Nitrate and nitrite nitrogen", 0, 5, "g N.m-3", "S"),
    ("SNH", "Ammonia nitrogen", 31.56, 50, "g N.m-3", "S"),
    ("SND", "Soluble biodegradable organic nitrogen", 6.95, 1, "g N.m-3", "S"),
    ("XND", "Particulate biodegradable organic nitrogen", 10.59, 5, "g N.m-3", "X"),
    ("SALK", "Alkalinity", 7, 10, "mol.m-3", "S"),
]

# symbol, name, value, unit
KINETIC = [
    ("muH", "Heterotrophic maximum specific growth rate", 6.0, "d-1"),
    ("KS", "Half-saturation of substrate for heterotrophs", 20.0, "g COD.m-3"),
    ("KOH", "Half-saturation of oxygen for heterotrophs", 0.2, "g O2.m-3"),
    ("KNO", "Half-saturation of nitrate for heterotrophs", 0.5, "g N.m-3"),
    ("bH", "Heterotrophic decay rate", 0.62, "d-1"),
    ("etag", "Reduction of growth without oxygen", 0.8, "unitless"),
    ("etah", "Reduction of hydrolysis without oxygen", 0.4, "unitless"),
    ("kh", "Maximum specific hydrolysis rate", 3.0, "d-1"),
    ("KX", "Half-saturation of hydrolysis", 0.03, "g COD.g COD-1"),
    ("muA", "Autotrophic maximum specific growth rate", 0.8, "d-1"),
    ("KNH", "Half-saturation of ammonia for autotrophs", 1.0, "g N.m-3"),
    ("bA", "Autotrophic decay rate", 0.05, "d-1"),
    ("KOA", "Half-saturation of oxygen for autotrophs", 0.4, "g O2.m-3"),
    ("ka", "Ammonification rate", 0.08, "m3.g COD-1.d-1"),
]
STOICHIOMETRIC = [
    ("YH", "Heterotrophic yield", 0.67, "g COD.g COD-1"),
    ("YA", "Autotrophic yield", 0.24, "g COD.g N-1"),
    ("fP", "Fraction of biomass that becomes products", 0.08, "unitless"),
    ("iXB", "Nitrogen in biomass", 0.086, "g N.g COD-1"),
    ("iXP", "Nitrogen in products of decay", 0.06, "g N.g COD-1"),
]

# symbol, name, expression
CALCULATED = [
    ("satSS", "Substrate saturation", "SS / (KS + SS)"),
    ("satSO", "Oxygen saturation of heterotrophs", "SO / (KOH + SO)"),
    ("inhSO", "Oxygen inhibition of heterotrophs", "KOH / (KOH + SO)"),
    ("satSNO", "Nitrate saturation", "SNO / (KNO + SNO)"),
    ("satSNH", "Ammonia saturation of autotrophs", "SNH / (KNH + SNH)"),
    ("satSOA", "Oxygen saturation of autotrophs", "SO / (KOA + SO)"),
    (
        "hydrolysis",
        "Hydrolysis of substrate per unit of substrate",
        "kh * XB_H / (KX * XB_H + XS) * (satSO + etah * inhSO * satSNO)",
    ),
]

_GROWTH_O2 = {
    "SS": "-(1.0 / YH)",
    "XB_H": 1,
    "SO": "-((1.0 - YH) / YH)",
    "SNH": "-iXB",
    "SALK": "-(iXB / 14.0)",
}
_GROWTH_NO3 = {
    "SS": "-(1.0 / YH)",
    "XB_H": 1,
    "SNO": "-((1.0 - YH) / (2.86 * YH))",
    "SNH": "-iXB",
    "SALK": "(1.0 - YH) / (14.0 * 2.86 * YH) - iXB / 14.0",
}
_NITRIFICATION = {
    "XB_A": 1,
    "SO": "-((4.57 - YA) / YA)",
    "SNO": "1.0 / YA",
    "SNH": "-(iXB + 1.0 / YA)",
    "SALK": "-(iXB / 14.0) - 1.0 / (7.0 * YA)",
}
_PRODUCTS = {"XS": "1.0 - fP", "XP": "fP", "XND": "iXB - fP * iXP"}

# name, coefficients, rate
PROCESSES = [
    ("Aerobic growth of heterotrophs", _GROWTH_O2, "muH * satSS * satSO * XB_H"),
    ("Anoxic growth of heterotrophs", _GROWTH_NO3, "muH * etag * satSS * inhSO * satSNO * XB_H"),
    ("Aerobic growth of autotrophs", _NITRIFICATION, "muA * satSNH * satSOA * XB_A"),
    ("Decay of heterotrophs", {"XB_H": -1, **_PRODUCTS}, "bH * XB_H"),
    ("Decay of autotrophs", {"XB_A": -1, **_PRODUCTS}, "bA * XB_A"),
    (
        "Ammonification of soluble organic nitrogen",
        {"SND": -1, "SNH": 1, "SALK": "1.0 / 14.0"},
        "ka * SND * XB_H",
    ),
    ("Hydrolysis of entrapped organics", {"XS": -1, "SS": 1}, "hydrolysis * XS"),
    ("Hydrolysis of entrapped organic nitrogen", {"XND": -1, "SND": 1}, "hydrolysis * XND"),
]


def _header(*names):
    return [None, *map(Header, names)]


def sheets():
    """The workbook's worksheets, each as its rows from row 1 and column A."""
    help_sheet = [
        ["ASM1 written by hand from Henze et al. (1987)."],
        ["Constants at 20 degC, with no temperature correction."],
    ]

    parameters = [[]]
    for group, constants in (("Kinetic", KINETIC), ("Stoichiometric", STOICHIOMETRIC)):
        parameters += [
            [None, None, Header(f"{group} parameters"), f"Type({group})"],
            _header("Symbol", "Name", "Default", "Low limit", "High limit", "Unit", "Decimals")
            + _header("Rule", "Principle/comment")[1:],
            *([None, s, name, value, 0, 1000000, unit, 3] for s, name, value, unit in constants),
            [],
        ]

    symbols = [component[0] for component in COMPONENTS]
    matrix = [
        [],
        [None, None, None, Header("Gujer kinetic matrix")],
        _header("j", "Symbol", "Name", *symbols, "Rate", "Unit", "Reaction"),
    ]
    for j, (name, coefficients, rate) in enumerate(PROCESSES, start=1):
        cells = [coefficients.get(symbol) for symbol in symbols]
        matrix.append([None, j, f"r{j}", name, *cells, rate, "g.m-3.d-1"])

    components = [
        [],
        [None, None, Header("Components")],
        _header("Symbol", "Name", "Influent", "Initial concentration", "Primary effluent")
        + _header("Activated sludge", "Digester", "Low limit", "High limit", "Unit")[1:]
        + _header("Decimals", "Phase", "Particle size", "Handling", "SV group")[1:],
    ]
    for symbol, name, influent, initial, unit, size in COMPONENTS:
        values = [influent, initial, influent, initial, initial]
        row = [None, symbol, name, *values, 0, 1000000, unit, 2, "L", size, "Integrated"]
        components.append(row)

    calculated = [
        [],
        [None, None, Header("Kinetic calculated variables"), "Type(Kinetic)"],
        _header("Symbol", "Name", "Expression", "Value", "Unit", "Decimals", "Rule")
        + _header("Principle/comment")[1:],
        *([None, s, name, text, None, "unitless", 3] for s, name, text in CALCULATED),
    ]
    return {
        "Help": help_sheet,
        "Parameters": parameters,
        "Model": matrix,
        "Components": components,
        "Calculated variables": calculated,
    }
