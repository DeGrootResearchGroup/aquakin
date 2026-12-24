"""``ozone_bromate``'s elementary reactions are von Gunten & Hoigne (1994)'s
(#1739), with the ozone decay of Staehelin & Hoigne (1985) and the OH +
carbonate constants of Buxton et al. (1988). This verification is PARTIAL:
the lumped reactions (below) are checked only in their first step's rate.

von Gunten & Hoigne (1994), Environ. Sci. Technol. 28(7), 1234-1242, Table 1
(molecular ozone mechanism) and Table 2 (hydroxyl radical mechanism) give
each reaction and its rate constant at 20 degC in M-1 s-1, transcribed below
from the paper before reading the model's reactions. Each of the model's
reactions that is one of them is compared with it: its rate as mass action on
the reacting species, with HOBr split into OBr- by pKa 8.8 (Table 1 reaction
5) and C_T into HCO3- and CO3^2- by the carbonate pKa's, at several pH, and
its stoichiometry in the bromine species.

- **OH + CO3^2-** (``k_OH_CO3``): reaction 19's constant is illegible in the
  held copy of von Gunten & Hoigne; Buxton et al. (1988), J. Phys. Chem. Ref.
  Data 17(2), 513-886, Table 8 entry 19 (p. 677) selects 3.9e8 M-1 s-1. Entry
  18 there selects 8.5e6 for OH + HCO3-, von Gunten & Hoigne's reaction 20.
- **Ozone decay** (``O3_decay_OH``): Staehelin & Hoigne (1985), Environ. Sci.
  Technol. 19(12), 1206-1213, Schemes I and II: O3 + OH- (step 1) gives O2-
  and HO2, two radicals. With no promoter or initiator, eq 11a gives an ozone
  loss of 3 k1 [OH-][O3] (the initiation and the O3 each O2- then consumes)
  and eqs 2 and 9 an OH formation of 2 k1 [OH-][O3] (#1756). Staehelin &
  Hoigne (1982), Environ. Sci. Technol. 16(10), 676-681, measured that loss
  as 175 x 10^(pH - 14) per unit ozone on the pH scale (eq 3'), the scale the
  model writes [OH-] on, so k1 there is 175 / 3; their 70 (eq 14) is on the
  analytical [OH-]. Its rate, stoichiometry and ozone loss are checked.

Not covered, and why:

- **Lumped reactions**: ``OH_Br_oxidation`` (bromide to HOBr through OH,
  Table 2 reactions 11-13 and later steps lumped), ``OH_HOBr_to_bromate``'s
  products (reactions 16-17 then 23-27 lumped into bromate) and
  ``OH_scavenging`` (a condition). Their rate constants for the first step are
  checked where one is printed.
- **Reaction 3b** (O3 + HOBr, < 0.013 M-1 s-1) is not in the model: below
  any rate that matters next to reaction 3a's 100 M-1 s-1 on OBr-.
- **Reaction 4** is printed as > 1e5 M-1 s-1: the model takes the bound.

One named difference: the model writes the carbonate fractions as products of
two acid-base switches, which differ from the exact three-species fractions
by a term 10^(pKa1 - pKa2) = 1e-4 in the denominator (its reactions'
comment). The comparison reproduces the product, and a test bounds its
departure from the exact fraction.
"""

import numpy as np
import pytest

import aquakin

#: Table 1 and Table 2 of von Gunten & Hoigne (1994): (k at 20 degC in
#: M-1 s-1, the reaction's number).
PUBLISHED = {
    "O3 + Br-": (160.0, "1"),
    "O3 + OBr- -> 2 O2 + Br-": (330.0, "2"),
    "O3 + OBr- -> BrO2- + O2": (100.0, "3a"),
    "BrO2- + O3 -> BrO3-": (1.0e5, "4 (printed > 1e5)"),
    "OH + OBr-": (4.5e9, "16"),
    "OH + HOBr": (2.0e9, "17"),
    "CO3- + OBr-": (4.3e7, "18"),
    "HCO3- + OH": (8.5e6, "20"),
    "BrO2- + CO3-": (1.1e8, "25"),
    "OH + CO3^2-": (3.9e8, "19 (Buxton et al. 1988, Table 8 entry 19)"),
    "O3 + OH-": (175.0 / 3, "Staehelin & Hoigne (1982), eq 3' per initiation"),
}
PKA_HOBR = 8.8  # Table 1 reaction 5: "9 (8.8)"
PKA_HCO3 = 10.3  # Table 2 reaction 21

#: Each model reaction that is a published one: (its reactants, the
#: published reaction(s) by key with the species they act on, and the
#: product in the bromine species).
MODEL = {
    "O3_Br_direct": (("O3", "Br-"), "O3 + Br-", {"Br-": -1, "HOBr": 1}),
    "O3_OBr_reduction": (("O3", "OBr-"), "O3 + OBr- -> 2 O2 + Br-", {"HOBr": -1, "Br-": 1}),
    "O3_OBr_oxidation": (("O3", "OBr-"), "O3 + OBr- -> BrO2- + O2", {"HOBr": -1, "BrO2-": 1}),
    "O3_BrO2_oxidation": (("O3", "BrO2-"), "BrO2- + O3 -> BrO3-", {"BrO2-": -1, "BrO3-": 1}),
    "OH_HCO3": (("OH", "HCO3-"), "HCO3- + OH", {}),
    "OH_CO3": (("OH", "CO3^2-"), "OH + CO3^2-", {}),
    "O3_decay_OH": (("O3", "OH-"), "O3 + OH-", {}),
    "CO3_OBr_oxidation": (("CO3rad", "OBr-"), "CO3- + OBr-", None),
    "CO3_BrO2_oxidation": (("CO3rad", "BrO2-"), "BrO2- + CO3-", None),
}

STATE = {"O3": 2e-5, "Br-": 3e-6, "HOBr": 1e-6, "BrO2-": 2e-7, "BrO3-": 1e-7, "OH": 1e-12,
         "C_T": 2e-3, "CO3rad": 1e-11}


def _published_concentration(name, pH):
    """The reacting form's concentration at ``pH``: OBr- and HOBr split by
    pKa 8.8, HCO3- from C_T (CO3^2- negligible below pH 9; H2CO3 by the
    model's own pKa 6.3, which the paper does not print)."""
    if name == "OBr-":
        return STATE["HOBr"] / (1 + 10 ** (PKA_HOBR - pH))
    if name == "HOBr_acid":
        return STATE["HOBr"] / (1 + 10 ** (pH - PKA_HOBR))
    if name == "HCO3-":
        return STATE["C_T"] * _hco3_fraction(pH, exact=False)
    if name == "CO3^2-":
        return STATE["C_T"] * _co3_fraction(pH)
    if name == "OH-":
        return 10.0 ** (pH - 14.0)  # [OH-] in mol/L, as the model writes it
    return STATE[name]


def _co3_fraction(pH):
    """CO3^2-'s share of C_T as the model writes it: the product of the two
    switches (the named difference)."""
    h, k1, k2 = 10.0**-pH, 10.0**-6.3, 10.0**-PKA_HCO3
    return k1 / (h + k1) * k2 / (h + k2)


def _hco3_fraction(pH, exact):
    """HCO3-'s share of C_T: the exact three-species fraction, or the
    model's product of two switches (the named difference)."""
    h, k1, k2 = 10.0**-pH, 10.0**-6.3, 10.0**-PKA_HCO3
    if exact:
        return h * k1 / (h * h + h * k1 + k1 * k2)
    return k1 / (h + k1) * h / (h + k2)


def _model_rates(pH):
    m = aquakin.load_model("ozone_bromate")
    C = m.concentrations(STATE)
    cond = {"pH": np.asarray([pH]), "OH_scavenging": np.asarray([5e4])}
    r = np.asarray(m.rates(C, m.default_parameters(), cond, 0))
    return m, dict(zip(m.reaction_names, r, strict=True))


@pytest.mark.verifies(
    "ozone_bromate",
    source="von Gunten & Hoigne 1994, Tables 1 and 2; Staehelin & Hoigne 1982, 1985; Buxton et al. 1988",
    against="published_equations",
    scope="partial: the lumped reactions only in their first step's rate, and the OH + bromide step, which differs from the source mechanism (#1801)",
)
@pytest.mark.parametrize("pH", [6.5, 7.5, 8.5])
@pytest.mark.parametrize("reaction", sorted(MODEL))
def test_an_elementary_reaction_runs_at_the_published_rate(reaction, pH):
    _, rates = _model_rates(pH)
    reactants, key, _ = MODEL[reaction]
    k, _ = PUBLISHED[key]
    expected = k * np.prod([_published_concentration(s, pH) for s in reactants])
    assert expected > 0.0  # a reaction that never runs is compared only as 0 = 0
    assert rates[reaction] == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("pH", [6.5, 7.5, 8.5])
def test_oh_reacts_with_hobr_and_obr_at_their_published_rates(pH):
    """``OH_HOBr_to_bromate``'s rate is Table 2's reactions 17 (HOBr) and 16
    (OBr-) on their pKa split; its lumped products are not checked."""
    _, rates = _model_rates(pH)
    expected = STATE["OH"] * (
        PUBLISHED["OH + HOBr"][0] * _published_concentration("HOBr_acid", pH)
        + PUBLISHED["OH + OBr-"][0] * _published_concentration("OBr-", pH)
    )
    assert rates["OH_HOBr_to_bromate"] == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("reaction", sorted(r for r, v in MODEL.items() if v[2]))
def test_an_elementary_reaction_has_the_published_bromine_stoichiometry(reaction):
    m, _ = _model_rates(7.5)
    S = np.asarray(m.compute_stoich(m.default_parameters()))[m.reaction_names.index(reaction)]
    got = {s: S[m.species.index(s)] for s in ("Br-", "HOBr", "BrO2-", "BrO3-")}
    want = {s: float(MODEL[reaction][2].get(s, 0)) for s in got}
    assert got == want


@pytest.mark.parametrize("pH", [6.5, 7.5, 8.5, 9.5])
def test_the_carbonate_product_is_within_its_stated_bound(pH):
    exact = _hco3_fraction(pH, exact=True)
    assert _hco3_fraction(pH, exact=False) == pytest.approx(exact, rel=1.0001e-4)


#: The ozone decay's stoichiometry: Staehelin & Hoigne (1985) eqs 11a and 2/9.
O3_DECAY = {"O3": -3.0, "OH": 2.0}
#: Staehelin & Hoigne (1982), eq 3': the measured ozone loss, 175 x 10^(pH - 14)
#: s-1 per unit ozone, on the pH scale (20 degC, I = 0.15 M).
O3_LOSS_PH_SCALE = 175.0


@pytest.mark.parametrize("pH", [6.5, 7.5, 8.5])
def test_the_ozone_decay_loses_ozone_at_the_measured_rate(pH):
    """3 k_dec 10^(pH - 14) [O3] = 175 x 10^(pH - 14) [O3]: the model's ozone
    loss through the decay is Staehelin & Hoigne (1982)'s eq 3'."""
    m, rates = _model_rates(pH)
    S = np.asarray(m.compute_stoich(m.default_parameters()))[m.reaction_names.index("O3_decay_OH")]
    loss = -S[m.species.index("O3")] * rates["O3_decay_OH"]
    assert loss == pytest.approx(O3_LOSS_PH_SCALE * 10.0 ** (pH - 14.0) * STATE["O3"], rel=1e-9)


def test_the_ozone_decay_has_the_published_stoichiometry():
    m, _ = _model_rates(7.5)
    S = np.asarray(m.compute_stoich(m.default_parameters()))[m.reaction_names.index("O3_decay_OH")]
    got = {s: S[m.species.index(s)] for s in ("O3", "OH")}
    assert got == O3_DECAY
    # The lumped chain's radicals (O2-, HO2, O3-) are not carried, so the
    # reaction changes no other species.
    others = {s: S[k] for k, s in enumerate(m.species) if s not in O3_DECAY and S[k] != 0.0}
    assert others == {}


#: Errors planted in the model file: each must move a checked rate.
PLANTED = {
    "a rate constant": ("value: 160.0", "value: 170.0", "O3_Br_direct"),
    "the OH + CO3^2- constant": ("value: 3.9e8", "value: 4.2e8", "OH_CO3"),
    "the ozone decay constant": ("value: 58.333333333333336", "value: 70.0", "O3_decay_OH"),
    "the OBr- speciation dropped": (
        'rate: "k2 * [O3] * [HOBr] * (1 - pH_switch(pKa_HOBr))"', 'rate: "k2 * [O3] * [HOBr]"',
        "O3_OBr_oxidation",
    ),
}


@pytest.mark.parametrize("plant", sorted(PLANTED))
def test_a_planted_error_moves_a_checked_rate(tmp_path, plant):
    from pathlib import Path

    old, new, reaction = PLANTED[plant]
    text = (Path(aquakin.__file__).parent / "models" / "ozone_bromate.yaml").read_text()
    assert text.count(old) == 1
    path = tmp_path / "ozone_bromate.yaml"
    path.write_text(text.replace(old, new))
    planted = aquakin.load_model_from_file(path)
    cond = {"pH": np.asarray([7.5]), "OH_scavenging": np.asarray([5e4])}
    r = np.asarray(planted.rates(planted.concentrations(STATE), planted.default_parameters(),
                                 cond, 0))[planted.reaction_names.index(reaction)]
    reactants, key, _ = MODEL[reaction]
    expected = PUBLISHED[key][0] * np.prod([_published_concentration(s, 7.5) for s in reactants])
    assert r != pytest.approx(expected, rel=1e-9)
