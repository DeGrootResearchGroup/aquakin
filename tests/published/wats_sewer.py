"""The WATS sewer process model as published: its heterotrophic carbon and
sulfur processes, in plain NumPy.

Transcribed from Hvitved-Jacobsen, Vollertsen & Nielsen (2013), Sewer
Processes: Microbial and Chemical Process Engineering of Sewer Networks, 2nd
ed., CRC Press:

- the process matrices of Table 9.1 (aerobic, p. 300), Table 9.2 (anoxic,
  p. 301) and Table 9.3 (anaerobic, p. 302);
- the rate expressions they cite:
  - Eq. 5.1 (p. 183): aerobic growth in suspension;
  - Eq. 5.2 (p. 184): aerobic maintenance;
  - Eq. 5.3 (p. 185): aerobic growth in the biofilm, half order in DO;
  - Eq. 5.4 (p. 188): aerobic hydrolysis, water phase and biofilm together;
  - Eqs 5.27-5.31 (pp. 208-209): the DO switch and the anoxic counterparts;
  - Eqs 6.21-6.23 (pp. 249-250): anaerobic hydrolysis, fermentation and decay;
- the sulfur cycle of Table 9.4 (p. 303), with its rate expressions:
  - Eq. 6.24 (p. 251): sulfide formation in the biofilm, half order in
    S_F + S_A + X_S1, with alpha = 1.03 (Table 6.6, Eq. 4 text, p. 235);
  - Eqs 5.13 and 5.14 (pp. 197-198): chemical sulfide oxidation in the
    water, a power law in sulfide and DO with a rate constant weighted
    between H2S and HS-, alpha = 1.07 (p. 199);
  - Eqs 5.13 and 5.15 (pp. 197-198): biological sulfide oxidation in the
    water, with its bell-shaped pH factor, alpha = 1.10 (p. 199);
  - Eq. 5.16 (p. 201): sulfide oxidation in the biofilm, half order in
    sulfide and DO, with the same pH factor and alpha = 1.03.

All rates are in g COD/m3/d (p. 208), nitrate in g N/m3, and the constants
are per day, at 20 degC with ``alpha^(T - 20)``.

**Independence.** This was written from the book by a session that had
already read the model file for the validation work of #1630, so it is not
blind. Every term cites its equation, so it can be checked against the book
without the model file.

**The model's processes, one for one.** The book writes each process
against S_S = S_F + S_A, the fermentable substrate and the fermentation
products (Table 9.1, note a). It writes hydrolysis and fermentation once for
water and biofilm together (Eq. 5.4: X_Hw + eps X_Hf A/V). The model splits
each into the reactions listed in ``PROCESSES``:

- a growth or maintenance process on S_S becomes one on S_F and one on S_A,
  in proportion to each (the book does not say which is taken: a listed
  difference);
- Eq. 5.4's biomass sum becomes a water term and a biofilm term;
- maintenance becomes a substrate row and a biomass row (Table 9.1, note b:
  from S_S, or from X_Hw "if S_S is not sufficiently available").

**Not here:**

- The book's anaerobic decay of X_Hw (Table 9.3, Eq. 6.23) has no value for
  d_H,ana and applies "only if the biomass is exposed to long-term anaerobic
  conditions" (p. 250). The model omits it: a named difference of the
  comparison.
- Table 9.4's metal-sulfide precipitation, H2S emission and concrete
  corrosion: the model has no metal, gas or wall states.
- Sulfate is not compared. Table 9.4 books the oxidized sulfur to it; the
  model also books the organic sulfur it gives each carbon row, which the
  book's tables do not have. The other nutrient columns (ammonium, phosphate
  and inorganic carbon) are likewise the model's own.
- The pH. The model derives it from a charge balance (its ``speciation:``
  block); the comparison passes the model's pH to the reference, so the
  charge balance is not checked here.
- Sulfide formation's substrate. Table 9.4 has no carbon column for it; the
  model takes 2 g COD of S_F per g S (eight electrons per sulfur), which
  ``stoichiometry``'s ``srb_cod_per_s`` reproduces.

**Constants.** Where Table 9.6 (p. 308) gives one value, ``CONSTANTS`` holds
it. Where the book gives a range (``BOOK_RANGES``) or no value, ``CONSTANTS``
holds the value the comparison runs at: the shipped default, which a
separate test checks lies inside the book's range.
"""

import numpy as np

#: The book's species, in its order: fermentable substrate, fermentation
#: products (VFA), suspended heterotrophs, fast and slow hydrolysable
#: substrate, dissolved oxygen, nitrate, dissolved sulfide S(-II) (g S/m3).
SPECIES = ("S_F", "S_A", "X_Hw", "X_S1", "X_S2", "S_O", "S_NO3", "S_SII")

#: Each process, by the book's process, the substrate it takes and where it
#: runs: ``(book process, equation, substrate, phase)``.
_PROCESSES = {
    "growth_aer_F_water": ("growth_aer", "5.1", "S_F", "water"),
    "growth_anox_F_water": ("growth_anox", "5.28", "S_F", "water"),
    "growth_aer_A_water": ("growth_aer", "5.1", "S_A", "water"),
    "growth_anox_A_water": ("growth_anox", "5.28", "S_A", "water"),
    "growth_aer_F_biofilm": ("growth_aer", "5.3", "S_F", "biofilm"),
    "growth_anox_F_biofilm": ("growth_anox", "5.30", "S_F", "biofilm"),
    "growth_aer_A_biofilm": ("growth_aer", "5.3", "S_A", "biofilm"),
    "growth_anox_A_biofilm": ("growth_anox", "5.30", "S_A", "biofilm"),
    **{
        f"hydrolysis_{cond}_{n}_{phase}": (f"hydrolysis_{cond}", eq, n, phase)
        for n in ("X_S1", "X_S2")
        for phase in ("water", "biofilm")
        for cond, eq in (("aer", "5.4"), ("anox", "5.31"), ("ana", "6.21"))
    },
    "maintenance_aer_F_substrate": ("maintenance_aer", "5.2", "S_F", "substrate"),
    "maintenance_aer_F_biomass": ("maintenance_aer", "5.2", "S_F", "biomass"),
    "maintenance_aer_A_substrate": ("maintenance_aer", "5.2", "S_A", "substrate"),
    "maintenance_aer_A_biomass": ("maintenance_aer", "5.2", "S_A", "biomass"),
    "maintenance_anox_F_substrate": ("maintenance_anox", "5.29", "S_F", "substrate"),
    "maintenance_anox_F_biomass": ("maintenance_anox", "5.29", "S_F", "biomass"),
    "maintenance_anox_A_substrate": ("maintenance_anox", "5.29", "S_A", "substrate"),
    "maintenance_anox_A_biomass": ("maintenance_anox", "5.29", "S_A", "biomass"),
    "fermentation_water": ("fermentation", "6.22", "S_F", "water"),
    "fermentation_biofilm": ("fermentation", "6.22", "S_F", "biofilm"),
    "sulfide_formation_biofilm": ("sulfide_formation", "6.24", "S_SII", "biofilm"),
    "sulfide_oxidation_chemical_water": ("sulfide_oxidation_chemical", "5.14", "S_SII", "water"),
    "sulfide_oxidation_biological_water": ("sulfide_oxidation_biological", "5.15", "S_SII", "water"),
    "sulfide_oxidation_biofilm": ("sulfide_oxidation_biofilm", "5.16", "S_SII", "biofilm"),
}
PROCESSES = tuple(_PROCESSES)

#: The book's constants (Table 9.6 and the equations' text) in its symbols;
#: see the module docstring for which are the book's single values.
CONSTANTS = {
    "mu_H": 6.7,  # 1/d, Eq. 5.1
    "Y_Hw": 0.55,  # Eq. 5.1
    "Y_Hf": 0.55,  # Eq. 5.3
    "Y_H_NO3": 0.35,  # Table 9.2, water and biofilm
    "K_Sw": 1.0,  # g COD/m3, Eq. 5.1
    "K_Sf": 5.0,  # g COD/m3, Eq. 5.3
    "K_O": 0.05,  # g O2/m3, Eq. 5.27
    "K_NO3": 0.5,  # g N/m3, Eq. 5.28
    "q_m": 1.0,  # 1/d, Eq. 5.2
    "k_half": 4.0,  # (g O2/m3)^0.5 m/d, Eq. 5.3
    "k_half_NO3": 7.95,  # (g N/m3)^0.5 m/d, Eq. 5.30
    "eps": 0.15,  # Eq. 5.4
    "k_h1": 5.0,  # 1/d, Eq. 5.4
    "k_h2": 0.5,
    "K_X1": 1.5,  # g COD/g COD, Eq. 5.4
    "K_X2": 0.5,
    "eta_NO3": 0.51,  # Eqs 5.28, 5.31
    "eta_h_ana": 0.21,  # Eq. 6.21
    "q_ferm": 3.0,  # 1/d, Eq. 6.22
    "K_ferm": 20.0,  # g COD/m3, Eq. 6.22
    "alpha_w": 1.07,  # Eq. 5.1
    "alpha_f": 1.05,  # Eq. 5.3
    "a_SRB": 0.036,  # g^0.5 m^-0.5 /d: Eq. 6.24, curve A of Fig. 6.4 (0.0015 /h)
    "alpha_s": 1.03,  # Eq. 6.24 (Table 6.6, Eq. 4: 3 % per degC) and Eq. 5.16 (p. 201)
    "k_H2S_c": 0.96,  # /d, Eq. 5.14: 0.04 /h (p. 198)
    "k_HS_c": 12.0,  # /d, Eq. 5.14: 0.5 /h
    "pK_a1": 7.1,  # Eq. 5.14, Ka1 = 10^-7.1
    "k_b_pHopt": 19.92,  # /d, Eq. 5.15
    "omega_b": 25.0,  # Eq. 5.15 (p. 199)
    "pH_opt": 8.0,  # Eq. 5.15
    "alpha_b": 1.10,  # p. 199
    "n1": 0.9,  # Eq. 5.13
    "n2": 0.15,
    "k_ox_f": 2.0,  # Eq. 5.16: site-specific, no value given
    "RC_c": 0.8,  # g S/g O2, Table 9.4 note a and Section 5.5
    "RC_b": 2.0,  # g S/g O2, water and biofilm (p. 196)
}

#: Table 9.6 (p. 308): the ranges the book gives, ``{symbol: (low, high)}``.
BOOK_RANGES = {
    "mu_H": (4.0, 8.0),
    "Y_Hw": (0.5, 0.6),
    "Y_Hf": (0.5, 0.6),
    "Y_H_NO3": (0.3, 0.4),
    "K_Sw": (0.5, 2.0),
    "K_O": (0.01, 0.5),
    "K_NO3": (0.5, 1.0),
    "q_m": (0.5, 1.0),
    "eps": (0.1, 0.2),
    "n1": (0.8, 1.0),  # p. 197
    "n2": (0.1, 0.2),
    "pH_opt": (7.5, 8.5),  # p. 199
}

#: g O2 per g nitrate-N (Eqs 5.30, 9.2): the exact 40/14 the book prints
#: rounded as 2.86.
O2_PER_NO3_N = 40.0 / 14.0


def _on(s, k):  # S / (K + S)
    return s / (k + s)


def _off(s, k):  # K / (K + S), Eq. 5.27
    return k / (k + s)


def rates(
    c: dict,
    T_celsius: float,
    *,
    A_V: float,
    X_BF: float,
    pH: float,
    scale: dict | None = None,
    half_order_guard: float = 0.0,
    maintenance_K: float | None = None,
    abs_guard: float = 0.0,
) -> np.ndarray:
    """The rate of each of ``PROCESSES`` (g COD/m3/d; the sulfur processes in
    g S/m3/d) at concentrations ``c`` (by ``SPECIES`` name), ``T_celsius``,
    biofilm area per volume ``A_V`` (1/m), biofilm biomass ``X_BF`` (the
    book's X_Hf, g COD/m2) and ``pH``.

    The model's anoxic constants are the aerobic ones times ``eta_NO3`` (Eqs
    5.28, 5.29 and 5.31 give the anoxic ones their own symbols), so the
    anoxic rates are written that way here.

    ``half_order_guard`` writes a power S^n as S (S + guard)^(n - 1).
    ``maintenance_K`` switches maintenance from S_S to X_Hw smoothly, with
    S_S / (K + S_S) of it from S_S; ``None`` is the book's sharp switch.
    ``abs_guard`` writes |x| as (x^2 + guard)^0.5. Each reproduces a listed
    difference. ``scale`` multiplies the constants of ``CONSTANTS``.
    """
    k = {name: v * (scale or {}).get(name, 1.0) for name, v in CONSTANTS.items()}
    S_F, S_A, X_Hw = c["S_F"], c["S_A"], c["X_Hw"]
    S_O, S_NO3 = c["S_O"], c["S_NO3"]
    S_S = S_F + S_A
    share = {"S_F": S_F / S_S if S_S > 0 else 1.0, "S_A": S_A / S_S if S_S > 0 else 0.0}
    aw = k["alpha_w"] ** (T_celsius - 20.0)
    af = k["alpha_f"] ** (T_celsius - 20.0)
    aerobic = _on(S_O, k["K_O"])
    anoxic = _off(S_O, k["K_O"]) * _on(S_NO3, k["K_NO3"])
    anaerobic = _off(S_O, k["K_O"]) * _off(S_NO3, k["K_NO3"])
    biomass = {"water": X_Hw, "biofilm": k["eps"] * X_BF * A_V}  # Eq. 5.4's sum, split
    if maintenance_K is None:
        from_substrate = 1.0 if S_S > 0 else 0.0
    else:
        from_substrate = S_S / (maintenance_K + S_S)

    def power(s, n):  # S^n (Eqs 5.3, 5.13, 5.16, 5.30, 6.24)
        return s * (s + half_order_guard) ** (n - 1.0)

    def half(s):
        return power(s, 0.5)

    def growth(cond, phase):  # the whole process on S_S
        if phase == "water":  # Eqs 5.1, 5.28
            rate = k["mu_H"] * S_S / (k["K_Sw"] + S_S) * X_Hw * aw
            return rate * (aerobic if cond == "aer" else k["eta_NO3"] * anoxic)
        if cond == "aer":  # Eq. 5.3
            flux = k["k_half"] * half(S_O) * k["Y_Hf"] / (1.0 - k["Y_Hf"])
        else:  # Eq. 5.30, nitrate flux in oxygen equivalents
            flux = (k["k_half_NO3"] * half(S_NO3) * O2_PER_NO3_N * k["Y_H_NO3"]
                    / (1.0 - k["Y_H_NO3"]) * _off(S_O, k["K_O"]))
        return flux * S_S / (k["K_Sf"] + S_S) * A_V * af

    def hydrolysis(cond, n, phase):  # Eqs 5.4, 5.31, 6.21
        ratio = c[n] / X_Hw
        index = n[-1]
        base = k[f"k_h{index}"] * ratio / (k[f"K_X{index}"] + ratio) * biomass[phase] * aw
        return base * {"aer": aerobic, "anox": k["eta_NO3"] * anoxic,
                       "ana": k["eta_h_ana"] * anaerobic}[cond]

    def maintenance(cond):  # Eqs 5.2, 5.29
        return k["q_m"] * X_Hw * aw * (aerobic if cond == "aer" else anoxic)

    S_SII = c["S_SII"]
    # Eq. 5.15's pH factor, shared by the biofilm (p. 201).
    distance = (abs_guard + (k["pH_opt"] - pH) ** 2) ** 0.5 if abs_guard else abs(k["pH_opt"] - pH)
    f_pH = k["omega_b"] / (k["omega_b"] + 10.0 ** distance - 1.0)
    # Eq. 5.14: Ka1 / 10^-pH is the HS- to H2S ratio.
    ratio_HS = 10.0 ** (pH - k["pK_a1"])
    k_c = (k["k_H2S_c"] + k["k_HS_c"] * ratio_HS) / (1.0 + ratio_HS)
    oxygen_power = power(S_SII, k["n1"]) * power(S_O, k["n2"])  # Eq. 5.13
    sulfur = {
        "sulfide_formation": (k["a_SRB"] * half(S_F + S_A + c["X_S1"])  # Eq. 6.24
                              * _off(S_O, k["K_O"]) * _off(S_NO3, k["K_NO3"]) * A_V
                              * k["alpha_s"] ** (T_celsius - 20.0)),
        # Chemical oxidation's alpha is 1.07 (p. 199), the value of alpha_w.
        "sulfide_oxidation_chemical": k_c * oxygen_power * aw,
        "sulfide_oxidation_biological": (k["k_b_pHopt"] * f_pH * oxygen_power
                                         * k["alpha_b"] ** (T_celsius - 20.0)),
        "sulfide_oxidation_biofilm": (k["k_ox_f"] * half(S_SII) * half(S_O) * f_pH * A_V  # Eq. 5.16
                                      * k["alpha_s"] ** (T_celsius - 20.0)),
    }

    out = []
    for name in PROCESSES:
        process, _, which, where = _PROCESSES[name]
        kind, cond = process.split("_", 1) if "_" in process else (process, "")
        if kind == "sulfide":
            kind = "sulfur"
        if kind == "growth":
            out.append(share[which] * growth(cond, where))
        elif kind == "hydrolysis":
            out.append(hydrolysis(cond, which, where))
        elif kind == "maintenance":
            part = from_substrate if where == "substrate" else 1.0 - from_substrate
            out.append(share[which] * part * maintenance(cond))
        elif kind == "fermentation":  # Eq. 6.22
            out.append(k["q_ferm"] * S_F / (k["K_ferm"] + S_F) * anaerobic * biomass[where] * aw)
        else:
            out.append(sulfur[process])
    return np.array(out)


def stoichiometry(scale: dict | None = None, srb_cod_per_s: float = 0.0) -> np.ndarray:
    """Tables 9.1-9.4, one row per ``PROCESSES`` entry, shape
    ``(len(PROCESSES), len(SPECIES))``; ``scale`` multiplies the yields and
    reaction coefficients. ``srb_cod_per_s`` (g COD of S_F per g S) gives
    sulfide formation the substrate Table 9.4 leaves out (a listed
    difference)."""
    k = {name: v * (scale or {}).get(name, 1.0) for name, v in CONSTANTS.items()}
    col = {s: n for n, s in enumerate(SPECIES)}
    out = np.zeros((len(PROCESSES), len(SPECIES)))
    for j, name in enumerate(PROCESSES):
        process, _, which, where = _PROCESSES[name]
        row = out[j]
        if process.startswith("growth"):
            if process == "growth_aer":  # Table 9.1
                Y = k["Y_Hw"] if where == "water" else k["Y_Hf"]
                row[col["S_O"]] = -(1.0 - Y) / Y
            else:  # Table 9.2
                Y = k["Y_H_NO3"]
                row[col["S_NO3"]] = -(1.0 - Y) / (O2_PER_NO3_N * Y)
            row[col[which]] = -1.0 / Y
            row[col["X_Hw"]] = 1.0
        elif process.startswith("hydrolysis"):  # its product is fermentable (Table 9.3)
            row[col[which]] = -1.0
            row[col["S_F"]] = 1.0
        elif process.startswith("maintenance"):  # Table 9.1 note b; Table 9.2
            row[col[which] if where == "substrate" else col["X_Hw"]] = -1.0
            if process == "maintenance_aer":
                row[col["S_O"]] = -1.0
            else:
                row[col["S_NO3"]] = -1.0 / O2_PER_NO3_N
        elif process == "fermentation":  # Table 9.3
            row[col["S_F"]] = -1.0
            row[col["S_A"]] = 1.0
        elif process == "sulfide_formation":  # Table 9.4
            row[col["S_SII"]] = 1.0
            row[col["S_F"]] = -srb_cod_per_s
        else:  # Table 9.4: the oxidations take 1/RC g O2 per g S
            rc = k["RC_c"] if process == "sulfide_oxidation_chemical" else k["RC_b"]
            row[col["S_SII"]] = -1.0
            row[col["S_O"]] = -1.0 / rc
    return out
