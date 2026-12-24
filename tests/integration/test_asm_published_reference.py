"""Literature-anchored correctness gate for the bio-P / nitrification ASM models.

The ASM2d / ASM2d-TUD / ASM3 / ASM3-BioP models were imported from a vendor
tool and carried six latent bugs (a heterotroph-decay biomass swap, autotroph
and PAO Monod terms collapsed onto the heterotroph half-saturation constants,
and dropped chemical-precipitation metals). Every one of them **conserves COD /
N / P**, so the continuity suite (``test_asm_continuity.py``) passed while
nitrification and bio-P were broken -- conservation cannot catch a wrong
half-saturation constant or a swapped biomass.

This module is the regression gate for exactly those classes of error. It is
anchored to the **published** models, not to any vendor implementation:

    Henze, M., Gujer, W., Mino, T. & van Loosdrecht, M. (2000). Activated Sludge
    Models ASM1, ASM2, ASM2d and ASM3. IWA Scientific & Technical Report No. 9.
    (ASM2d: Henze et al. 1999, Wat. Sci. Tech. 39(1), 165-182; ASM3: Gujer et
    al. 1999, Wat. Sci. Tech. 39(1), 183-193.)

Two of the three checks are deliberately **unit-basis-agnostic**, so they hold
regardless of the mol/L-vs-mol/m3 conventions a particular port happens to use:

1. ``group_kinetics`` -- a nitrifier / PAO process must *depend on* its own
   group's half-saturation constant and be *independent of* the heterotroph
   counterpart. This is tested by perturbing the parameter and watching the
   single reaction's rate, so it asserts the published *structure* of the
   kinetics (the autotroph term is the autotroph's, not a collapsed copy of the
   heterotroph's) without pinning a value in any particular unit basis.
2. ``structure`` -- the sign of each species' stoichiometric coefficient in a
   process (consumed / produced / absent). Catches the lysis biomass swap and
   the dropped precipitation metals.
3. ``value_constants`` -- a value check, used only for the constants whose
   published value is unambiguous in g/m3 (the nitrifier ammonia affinity
   ~1.0 gN/m3 and the PAO maximum poly-P ratio K_MAX = 0.34 gP/gCOD).

The vendor cross-check (``scripts/verify_sumo_asm.py``) is a separate,
spreadsheet-dependent tool run by hand; this gate needs nothing but the shipped
models and runs in the PR fast gate.
"""

import math

import pytest

import aquakin

# Per model: the published facts the conservation suite cannot see. See the
# module docstring for the structure and the literature anchor.
#
#   value_constants : {param: published value}                 (unambiguous g/m3)
#   group_kinetics  : [(process, [depends_on...], [independent_of...])]
#   structure       : [(process, {species: "+"|"-"|"0"})]
ASM_REFERENCE = {
    "asm2d": {
        "value_constants": {
            "KNH4_AUT": 1.0,   # nitrifier NH4 affinity, gN/m3
            "KP_AUT": 0.01,    # nitrifier phosphate affinity, gP/m3
            "KMAX": 0.34,      # PAO max poly-P ratio, gP/gCOD
        },
        "group_kinetics": [
            # Autotroph growth uses the nitrifier half-saturations, not the
            # heterotroph ones (the collapse bug pointed it at KNH4_H / KO2_H).
            # Its phosphate affinity is the nitrifiers' own too (Henze et al.
            # 2000, Table 4.3; #1819).
            ("Aerobic_growth_of_XAUT",
             ["KO2_AUT", "KNH4_AUT", "KP_AUT", "KALK_AUT"],
             ["KNH4_H", "KO2_H", "KP_H", "KALK_H"]),
            # Poly-P storage carries the maximum-ratio inhibition (K_MAX); the
            # import had dropped it, capping stored poly-P far too low.
            ("Aerobic_storage_of_XPP", ["KMAX"], []),
            ("Anoxic_storage_of_XPP", ["KMAX"], []),
            # The four heterotroph growth processes each have their own rate
            # (the import gave all four the aerobic-growth-on-SF rate): growth
            # on SA uses K_A, and anoxic growth carries eta_NO3 and the nitrate
            # saturation term.
            ("Aerobic_growth_on_SF", ["KF", "KO2_H"], ["KA_H", "etaNO3_H", "KNO3_H"]),
            ("Aerobic_growth_on_SA", ["KA_H", "KO2_H"], ["KF", "KA_PAO", "etaNO3_H", "KNO3_H"]),
            ("Anoxic_growth_on_SF", ["KF", "etaNO3_H", "KNO3_H", "KO2_H"], ["KA_H"]),
            ("Anoxic_growth_on_SA", ["KA_H", "etaNO3_H", "KNO3_H", "KO2_H"], ["KF", "KA_PAO"]),
            # The PAO processes use the PAO half-saturations: the import had
            # pointed them at the hydrolysis oxygen and nitrate constants and
            # the heterotroph nutrient and alkalinity ones (#1484).
            ("Aerobic_growth_of_XPAO",
             ["KO2_PAO", "KNH4_PAO", "KP_PAO", "KALK_PAO"],
             ["KO2_HYD", "KO2_H", "KNH4_H", "KP_H", "KALK_H"]),
            ("Anoxic_growth_of_XPAO",
             ["KO2_PAO", "KNO3_PAO", "KNH4_PAO", "KP_PAO", "KALK_PAO"],
             ["KNO3_HYD", "KNO3_H", "KO2_H", "KNH4_H", "KP_H", "KALK_H"]),
            ("Aerobic_storage_of_XPP", ["KO2_PAO", "KALK_PAO"], ["KO2_HYD", "KALK_H"]),
            ("Anoxic_storage_of_XPP", ["KO2_PAO", "KNO3_PAO", "KALK_PAO"],
             ["KNO3_HYD", "KALK_H"]),
            ("Storage_of_XPHA", ["KALK_PAO"], ["KALK_H"]),
            ("Lysis_of_XPAO", ["KALK_PAO"], ["KALK_H"]),
            ("Lysis_of_XPP", ["KALK_PAO"], ["KALK_H"]),
            ("Lysis_of_XPHA", ["KALK_PAO"], ["KALK_H"]),
        ],
        "structure": [
            # Heterotroph lysis decrements XH (not XAUT -- the swapped bug).
            ("Lysis_1", {"XH": "-", "XAUT": "0"}),
            ("Lysis_2", {"XAUT": "-", "XH": "0"}),
            # Chemical precipitation consumes phosphate + metal-hydroxide and
            # forms metal-phosphate (the metals were dropped, leaving only TSS).
            ("Precipitation", {"SPO4": "-", "XMeOH": "-", "XMeP": "+"}),
            ("Redissolution", {"SPO4": "+", "XMeOH": "+", "XMeP": "-"}),
        ],
    },
    "asm3": {
        "value_constants": {"KA_NH4": 1.0},   # nitrifier NH4 affinity, gN/m3
        "group_kinetics": [
            ("Growth_of_autotrophic_nitrifying_organisms",
             ["KA_O2", "KA_NH4", "KA_ALK"],
             ["KO2", "KNH4", "KALK"]),
        ],
        "structure": [
            ("Growth_of_autotrophic_nitrifying_organisms", {"XA": "+"}),
            ("Aerobic_endogenous_respiration_of_XA", {"XA": "-"}),
        ],
    },
    "asm3_biop": {
        # Rieger et al. (2001): Table 4 (PAO) and Table 8 (the calibrated ASM3
        # of Koch et al. 2000) (#1484).
        "value_constants": {"KNH_A": 1.0, "KNH_PAO": 0.05, "KPO4_H": 0.011,
                            "KPO4_A": 0.01, "iN_XI": 0.04, "iN_XS": 0.03},
        "group_kinetics": [
            ("Growth_of_autotrophic_nitrifying_organisms",
             ["KO_A", "KNH_A", "KHCO_A"],
             ["KO_H", "KNH_H", "KHCO_H"]),
            ("Aerobic_storage_of_XPP", ["Kmax_PAO"], []),
            ("Anoxic_storage_of_XPP", ["Kmax_PAO"], []),
            # The PAO processes use the PAO oxygen and nitrate half-saturations,
            # not the heterotrophs' (#1484).
            ("Aerobic_storage_of_XPP", ["KO_PAO"], ["KO_H"]),
            ("Anoxic_storage_of_XPP", ["KO_PAO", "KNO_PAO"], ["KO_H", "KNO_H"]),
            ("Aerobic_growth_of_XPAO", ["KO_PAO"], ["KO_H"]),
            ("Anoxic_growth_of_XPAO", ["KO_PAO", "KNO_PAO"], ["KO_H", "KNO_H"]),
            ("Aerobic_endogenous_respiration_of_XPAO", ["KO_PAO"], ["KO_H"]),
            ("Anoxic_endogenous_respiration_of_XPAO", ["KO_PAO", "KNO_PAO"], ["KO_H", "KNO_H"]),
            ("Aerobic_lysis_of_XPP", ["KO_PAO"], ["KO_H"]),
            ("Anoxic_lysis_of_XPP", ["KO_PAO", "KNO_PAO"], ["KO_H", "KNO_H"]),
            ("Aerobic_respiration_of_XPHA", ["KO_PAO"], ["KO_H"]),
            ("Anoxic_respiration_of_XPHA", ["KO_PAO", "KNO_PAO"], ["KO_H", "KNO_H"]),
            # PAO growth and storage read the PAO substrate, ammonium, phosphate
            # and bicarbonate constants, nitrifier growth its own phosphate one
            # (Rieger et al. 2001, Table 3; #1484).
            ("Aerobic_growth_of_XPAO", ["KNH_PAO", "KPO4_PAO", "KHCO_PAO"],
             ["KNH_H", "KPO4_H", "KHCO_H"]),
            ("Anoxic_growth_of_XPAO", ["KNH_PAO", "KPO4_PAO", "KHCO_PAO"],
             ["KNH_H", "KPO4_H", "KHCO_H"]),
            ("Storage_of_XPHA", ["KSS_PAO", "KHCO_PAO"], ["KSS_H", "KHCO_H"]),
            ("Aerobic_storage_of_XPP", ["KHCO_PAO"], ["KHCO_H"]),
            ("Growth_of_autotrophic_nitrifying_organisms", ["KPO4_A"], ["KPO4_H"]),
            # Autotroph anoxic respiration keeps the nitrate constant ASM3 gives
            # it and is untouched by the PAO one.
            ("Anoxic_endogenous_respiration_of_XAUT", ["KNO_H"], ["KNO_PAO"]),
        ],
        "structure": [
            ("Growth_of_autotrophic_nitrifying_organisms", {"XA": "+"}),
        ],
    },
    "asm2d_tud": {
        "value_constants": {"KNH_A": 1.0},
        "group_kinetics": [
            ("Aerobic_growth_of_XA",
             ["KO_A", "KNH_A"],
             # No alkalinity switch: Meijer (2004) Table 7b row 21, and
             # Hauduc et al. (2010) Table 1 (alkalinity not limiting).
             ["KN_H", "KO_HYD", "KHCO_H", "KHCO_PAO"]),
            ("Aerobic_storage_of_XPP", ["fPP_max"], []),
            ("Anoxic_storage_of_XPP", ["fPP_max"], []),
            # Heterotroph growth: one rate per substrate and electron acceptor.
            ("Aerobic_growth_of_XH_on_SF", ["KF", "KO_H"], ["Kac", "etaNO_H", "KNO_H"]),
            ("Aerobic_growth_of_XH_on_SA", ["Kac", "KO_H"], ["KF", "etaNO_H", "KNO_H"]),
            ("Anoxic_growth_of_XH_on_SF", ["KF", "etaNO_H", "KNO_H", "KO_H"], ["Kac"]),
            ("Anoxic_growth_of_XH_on_SA", ["Kac", "etaNO_H", "KNO_H", "KO_H"], ["KF"]),
            # The PAO processes use the PAO oxygen and nitrate half-saturations,
            # not the hydrolysis ones (#1484).
            ("Aerobic_PHA_consumption", ["KO_PAO"], ["KO_HYD"]),
            ("Aerobic_storage_of_XPP", ["KO_PAO"], ["KO_HYD"]),
            ("Aerobic_glycogen_formation", ["KO_PAO"], ["KO_HYD"]),
            ("Aerobic_maintenance", ["KO_PAO"], ["KO_HYD"]),
            ("Anoxic_storage_of_SA", ["KO_PAO", "KNO_PAO"], ["KNO_HYD"]),
            ("Anoxic_PHA_consumption", ["KO_PAO", "KNO_PAO"], ["KNO_HYD"]),
            ("Anoxic_storage_of_XPP", ["KO_PAO", "KNO_PAO"], ["KNO_HYD"]),
            ("Anoxic_glycogen_formation", ["KO_PAO", "KNO_PAO"], ["KNO_HYD"]),
            ("Anoxic_maintenance", ["KO_PAO", "KNO_PAO"], ["KNO_HYD"]),
        ],
        "structure": [
            ("Lysis_1", {"XH": "-", "XA": "0"}),
            ("Lysis_2", {"XA": "-", "XH": "0"}),
        ],
    },
}


def _probe_state(net):
    """A physical mixed-liquor probe state where every process's Monod terms are
    active and sensitive. Defaults are 1.0 g/m3 for each species; the stored
    poly-P / glycogen pools are lowered relative to the PAO biomass so the
    maximum-ratio inhibition term sits in its physical (positive) range."""
    over = {}
    if {"XPP", "XPAO"} <= set(net.species_index):
        over.update(XPP=0.05, XPAO=1.0)
    if "XGLY" in net.species_index:
        over["XGLY"] = 0.05
    return net.concentrations(over)


def _reaction_rate(net, process, params, state, cond):
    ri = net.reaction_names.index(process)
    return float(net.rates(state, params, cond, 0)[ri])


def _perturbed(params, idx):
    """Return params with entry idx changed by a detectable amount (x2, or +1
    when it is zero), for the dependency probe."""
    v = float(params[idx])
    new = 2.0 * v if v != 0.0 else 1.0
    return params.at[idx].set(new)


_MODELS = list(ASM_REFERENCE)


@pytest.mark.parametrize("name", _MODELS)
def test_value_constants_match_published(name):
    """The unambiguous-basis published constants (nitrifier NH4 affinity, PAO
    max poly-P ratio) are at their literature values -- not a heterotroph value
    a collapsed term inherited."""
    net = aquakin.load_model(name)
    pv = net.parameter_values({})
    for param, expected in ASM_REFERENCE[name]["value_constants"].items():
        assert param in net.param_index, f"{name}: missing parameter {param}"
        got = float(pv[net.param_index[param]])
        assert got == pytest.approx(expected), (
            f"{name}.{param} = {got}, published {expected}")


def test_asm2d_tud_anoxic_acetate_uptake_is_one_and_a_half_times_the_anaerobic():
    """The maximum anoxic acetate uptake rate is 1.5 * qAc (Meijer 2004, Table 6b;
    Kuba et al. 1994, Table 2): 12 per day at 20 deg C, not the 1.2 (0.15 * qAc)
    the model once shipped (#1547). Anoxic storage of SA runs at qAc_NO with no
    eta factor, so at a state saturating in acetate, nitrate and poly-P, and with
    no oxygen, it takes acetate up 1.5 times as fast as anaerobic storage of SA
    runs without nitrate."""
    net = aquakin.load_model("asm2d_tud")
    params = net.default_parameters()
    pv = {n: float(params[i]) for n, i in net.param_index.items()}
    assert pv["qAc"] == pytest.approx(8.0)
    assert pv["qAc_NO"] == pytest.approx(1.5 * pv["qAc"])

    cond = net.default_conditions().fields
    saturated = {"SA": 1e6, "SO": 0.0, "XPP": 0.05, "XGLY": 1e6, "XPAO": 1.0}
    anoxic = _reaction_rate(net, "Anoxic_storage_of_SA", params,
                            net.concentrations({**saturated, "SNO": 1e6}), cond)
    anaerobic = _reaction_rate(net, "Anaerobic_storage_of_SA", params,
                               net.concentrations({**saturated, "SNO": 0.0}), cond)
    assert anoxic / anaerobic == pytest.approx(1.5, rel=1e-3)


@pytest.mark.parametrize("name", _MODELS)
def test_group_kinetics_use_their_own_constants(name):
    """Each nitrifier / PAO process depends on its own group's half-saturation
    constants and is independent of the heterotroph counterparts -- the
    published kinetic structure the import collapsed. Unit-basis-agnostic: it
    perturbs a parameter and checks whether the single reaction's rate moves."""
    net = aquakin.load_model(name)
    params = net.default_parameters()
    cond = net.default_conditions().fields
    state = _probe_state(net)

    for process, depends_on, independent_of in ASM_REFERENCE[name]["group_kinetics"]:
        base = _reaction_rate(net, process, params, state, cond)
        for param in depends_on:
            idx = net.param_index[param]
            moved = _reaction_rate(net, process, _perturbed(params, idx), state, cond)
            assert moved != pytest.approx(base, rel=1e-9, abs=1e-30), (
                f"{name}: {process} should depend on {param} but its rate did "
                f"not change when {param} was perturbed (collapsed/dropped term?)")
        for param in independent_of:
            idx = net.param_index[param]
            same = _reaction_rate(net, process, _perturbed(params, idx), state, cond)
            assert same == pytest.approx(base, rel=1e-9, abs=1e-30), (
                f"{name}: {process} must NOT depend on the heterotroph constant "
                f"{param}, but its rate changed when {param} was perturbed "
                f"(autotroph term collapsed onto the heterotroph value?)")


@pytest.mark.parametrize("name", _MODELS)
def test_structural_participation_matches_published(name):
    """The sign of each species' stoichiometric coefficient in a process matches
    the published process matrix -- catching a swapped biomass (heterotroph
    decay applied to nitrifiers) or a dropped species (precipitation metals)."""
    net = aquakin.load_model(name)
    S = net.compute_stoich(net.default_parameters())
    ridx = {n: i for i, n in enumerate(net.reaction_names)}
    sidx = net.species_index

    for process, signs in ASM_REFERENCE[name]["structure"]:
        ri = ridx[process]
        for species, sign in signs.items():
            coeff = float(S[ri, sidx[species]])
            if sign == "+":
                assert coeff > 0.0, f"{name}.{process}: {species} should be produced (>0), got {coeff}"
            elif sign == "-":
                assert coeff < 0.0, f"{name}.{process}: {species} should be consumed (<0), got {coeff}"
            else:  # "0" -- species must not participate
                assert coeff == 0.0, f"{name}.{process}: {species} should not participate, got {coeff}"


# Heterotroph growth processes and their oxygen / nitrate species, per model.
_HETEROTROPH_GROWTH = {
    "asm2d": (("Aerobic_growth_on_SF", "Aerobic_growth_on_SA"),
              ("Anoxic_growth_on_SF", "Anoxic_growth_on_SA"), "SO2", "SNO3"),
    "asm2d_tud": (("Aerobic_growth_of_XH_on_SF", "Aerobic_growth_of_XH_on_SA"),
                  ("Anoxic_growth_of_XH_on_SF", "Anoxic_growth_of_XH_on_SA"), "SO", "SNO"),
}


@pytest.mark.parametrize("name", list(_HETEROTROPH_GROWTH))
def test_heterotroph_growth_switches_on_electron_acceptor(name):
    """Aerobic heterotroph growth stops without oxygen, anoxic growth stops
    without nitrate and is inhibited by oxygen, and growth on each substrate
    stops when that substrate is absent."""
    aerobic, anoxic, o2, no3 = _HETEROTROPH_GROWTH[name]
    net = aquakin.load_model(name)
    params = net.default_parameters()
    cond = net.default_conditions().fields

    def rate(process, **over):
        return _reaction_rate(net, process, params, net.concentrations(over), cond)

    for process in aerobic:
        assert rate(process, **{o2: 0.0}) == 0.0
        assert rate(process, **{no3: 0.0}) > 0.0
    for process in anoxic:
        assert rate(process, **{no3: 0.0}) == 0.0
        assert rate(process, **{o2: 0.0}) > rate(process, **{o2: 2.0}) > 0.0
    for on_sf, on_sa in (aerobic, anoxic):
        assert rate(on_sf, SF=0.0) == 0.0 and rate(on_sf, SA=0.0) > 0.0
        assert rate(on_sa, SA=0.0) == 0.0 and rate(on_sa, SF=0.0) > 0.0


# Rate at 10 deg C over rate at 20 deg C for a process whose only temperature-
# dependent constant is the one named: the published 10 deg C value over the
# 20 deg C one (IWA STR No. 9: Table 4.3 for ASM2d, Table 8.1 for ASM3).
#: asm2d_tud's hydrolysis saturation XS/(XS + K_X (XH + XPAO)) at 10 degC over
#: 20 degC, at the default XS = 80, XH = 1500, XPAO = 900 (K_X 0.1 at 20 degC,
#: times exp(1.10) at 10 degC; Meijer 2004, Table 6a row 6).
_TUD_X = 80.0 / 2400.0
_TUD_KX_SATURATION_RATIO = (_TUD_X / (0.1 * math.exp(1.10) + _TUD_X)) / (_TUD_X / (0.1 + _TUD_X))

_PUBLISHED_10C_RATIOS = {
    "asm2d": [
        ("Aerobic_hydrolysis", 2.0 / 3.0),            # K_h 3 -> 2
        ("Fermentation", 1.5 / 3.0),                  # q_fe 3 -> 1.5
        ("Aerobic_growth_on_SF", 3.0 / 6.0),          # mu_H 6 -> 3
        ("Lysis_1", 0.2 / 0.4),                       # b_H 0.4 -> 0.2
        ("Storage_of_XPHA", 2.0 / 3.0),               # q_PHA 3 -> 2
        ("Aerobic_storage_of_XPP", 1.0 / 1.5),        # q_PP 1.5 -> 1
        ("Aerobic_growth_of_XPAO", 0.67 / 1.0),       # mu_PAO 1 -> 0.67
        ("Lysis_of_XPAO", 0.1 / 0.2),                 # b_PAO 0.2 -> 0.1
        ("Lysis_of_XPP", 0.1 / 0.2),
        ("Lysis_of_XPHA", 0.1 / 0.2),
        ("Aerobic_growth_of_XAUT", 0.35 / 1.0),       # mu_AUT 1 -> 0.35
        ("Lysis_2", 0.05 / 0.15),                     # b_AUT 0.15 -> 0.05
        ("Precipitation", 1.0),                       # k_PRE 1 at both
        ("Redissolution", 1.0),                       # k_RED 0.6 at both
    ],
    "asm3": [
        ("Hydrolysis", 2.0 / 3.0),                    # k_H 3 -> 2
        ("Aerobic_storage_of_XSTO", 2.5 / 5.0),       # k_STO 5 -> 2.5
        ("Aerobic_growth_of_XH", 1.0 / 2.0),          # mu_H 2 -> 1
        ("Aerobic_endogenous_respiration_of_XH", 0.1 / 0.2),
        ("Anoxic_endogenous_respiration_of_XH", 0.05 / 0.1),
        ("Aerobic_respiration_of_XSTO", 0.1 / 0.2),
        ("Anoxic_respiration_of_XSTO", 0.05 / 0.1),
        ("Growth_of_autotrophic_nitrifying_organisms", 0.35 / 1.0),
        ("Aerobic_endogenous_respiration_of_XA", 0.05 / 0.15),
        ("Anoxic_endogenous_respiration_of_XA", 0.02 / 0.05),
    ],
    "asm3_biop": [
        # Rieger et al. (2001): theta_T per K, Table 8 (ASM3) and Table 4 (PAO).
        ("Hydrolysis", math.exp(-0.4)),
        ("Aerobic_storage_of_XSTO", math.exp(-0.7)),
        ("Aerobic_growth_of_XH", math.exp(-0.7)),
        ("Aerobic_endogenous_respiration_of_XH", math.exp(-0.7)),
        ("Aerobic_respiration_of_XSTO", math.exp(-0.7)),
        ("Growth_of_autotrophic_nitrifying_organisms", math.exp(-1.05)),
        ("Aerobic_endogenous_respiration_of_XAUT", math.exp(-1.05)),
        ("Storage_of_XPHA", math.exp(-0.4)),
        ("Aerobic_storage_of_XPP", math.exp(-0.4)),
        ("Aerobic_growth_of_XPAO", math.exp(-0.7)),
        ("Aerobic_endogenous_respiration_of_XPAO", math.exp(-0.7)),
        ("Aerobic_lysis_of_XPP", math.exp(-0.7)),
        ("Aerobic_respiration_of_XPHA", math.exp(-0.7)),
    ],
    # The TUD model (Meijer 2004): each rate constant k(T) = k20 * exp(c (T -
    # 20)) with Table 6a's c for hydrolysis, heterotrophs and nitrifiers. The
    # hydrolysis half-saturation K_X also falls with temperature (Table 6a row
    # 6, c = -0.110), so the hydrolysis ratio carries its saturation term at the
    # test state, X_S / (X_H + X_PAO) = 80 / 2400 (the defaults).
    "asm2d_tud": [
        ("Aerobic_hydrolysis", math.exp(-0.406) * _TUD_KX_SATURATION_RATIO),
        ("Fermentation", math.exp(-0.69)),                # q_fe, c 0.069
        ("Aerobic_growth_of_XH_on_SF", math.exp(-0.69)),  # mu_H, c 0.069
        ("Lysis_1", math.exp(-0.69)),                     # b_H, c 0.069
        ("Aerobic_growth_of_XA", math.exp(-1.05)),        # mu_A, c 0.105
        ("Lysis_2", math.exp(-1.10)),                     # b_A, c 0.110
        # The PAO rates take each one's own coefficient c, k(T) = k20 *
        # exp(c (T - 20)) (Meijer 2004, Table 6b; #1547).
        ("Anaerobic_storage_of_SA", math.exp(-0.90)),     # qAc, c 0.090
        ("Anaerobic_maintenance", math.exp(-0.69)),       # mAN, c 0.069
        ("Anoxic_storage_of_SA", math.exp(-0.90)),        # qAc_NO, c 0.090
        ("Aerobic_PHA_consumption", math.exp(-1.21)),     # kPHA, c 0.121
        ("Aerobic_storage_of_XPP", math.exp(-0.31)),      # kPP, c 0.031
        ("Aerobic_glycogen_formation", math.exp(-1.18)),  # kGLY, c 0.118
        ("Aerobic_maintenance", math.exp(-0.69)),         # mO, c 0.069
        ("Anoxic_maintenance", math.exp(-0.69)),          # mNO, c 0.069
    ],
    # asm3_2step writes theta as exp(slope): heterotroph respiration takes the
    # heterotroph growth slope 0.07, as ASM3 halves b_H and b_STO over 10 K.
    "asm3_2step": [
        ("Aerobic_endogenous_respiration_of_XH", 1.072508 ** -10),
        ("Aerobic_respiration_of_XSTO", 1.072508 ** -10),
    ],
}


@pytest.mark.parametrize("name,process,ratio",
                         [(n, p, r) for n, cases in _PUBLISHED_10C_RATIOS.items()
                          for p, r in cases])
def test_rate_constants_take_their_published_10C_values(name, process, ratio):
    """The ASM2d and ASM3 family rate constants follow the temperature
    condition: at 10 deg C each process runs at its published 10 deg C constant
    (#1475). The tolerance covers theta written to six significant figures."""
    net = aquakin.load_model(name)
    params = net.default_parameters()
    # The default mixed liquor, with every empty pool (stored products, the
    # metal solids) given 1 unit so every process runs.
    C = net.default_concentrations()
    state = C + (C == 0.0)
    cond = net.default_conditions()
    r20 = _reaction_rate(net, process, params, state, cond.with_(T=293.15).fields)
    r10 = _reaction_rate(net, process, params, state, cond.with_(T=283.15).fields)
    assert r20 != 0.0
    assert r10 / r20 == pytest.approx(ratio, rel=1e-5)


@pytest.mark.parametrize("process,store,rate_constant",
                         [("Lysis_of_XPP", "XPP", "bPP"), ("Lysis_of_XPHA", "XPHA", "bPHA")])
@pytest.mark.parametrize("xpao", [0.0, 900.0])
def test_asm2d_storage_lysis_is_first_order_in_the_store(process, store, rate_constant, xpao):
    """ASM2d's poly-P and PHA lysis rates are b * S_ALK/(K_ALK,PAO + S_ALK) * X_store,
    with no dependence on X_PAO: a stream carrying stored poly-P or PHA and no
    PAO biomass still lyses it (#1484)."""
    net = aquakin.load_model("asm2d")
    params = net.default_parameters()
    pv = {n: float(params[i]) for n, i in net.param_index.items()}
    state = net.concentrations({"XPAO": xpao, store: 250.0, "SALK": 0.005})
    got = _reaction_rate(net, process, params, state, net.default_conditions().fields)
    expected = pv[rate_constant] * 0.005 / (pv["KALK_PAO"] + 0.005) * 250.0
    assert got == pytest.approx(expected, rel=1e-12)
