"""Izzett et al. (1992): primary sludge digested at five retention times, as
printed in Soetemann et al. (2005), Water SA 31(4), Table 6.

Stirred laboratory digesters, 14 L of liquid under 1 L of headspace, 37 degC.
``FEED`` holds the printed feed at all five retention times. ``MEASURED`` holds
the results used to fit ``adm1`` (20, 15 and 12 d) and ``TEST_MEASURED`` those it
is scored on (10 and 7 d), which were added after its predictions had been
committed. The protocol (``.claude/notes/adm1-izzett-protocol.md``) fixes the
split, the ranges and the pass bars.

Units: g COD/L (equal to kg COD/m3), mg N/L, mg CaCO3/L of H2CO3* alkalinity,
L/d of gas at 20 degC.
"""

V_LIQUID = 14.0  # L
V_HEADSPACE = 1.0  # L
T_CELSIUS = 37.0

FIT_DAYS = (20, 15, 12)
TEST_DAYS = (10, 7)

#: retention time (d) -> flow (L/d), COD, VFA (as COD), TKN, ammonium (mg N/L),
#: alkalinity (mg CaCO3/L), pH
FEED = {
    20: dict(Q=0.70, COD=42.595, VFA=2.249, TKN=1171.0, FSA=244.0, alk=56.0, pH=5.28),
    15: dict(Q=0.93, COD=42.367, VFA=1.824, TKN=1075.0, FSA=221.0, alk=82.0, pH=5.42),
    12: dict(Q=1.17, COD=39.222, VFA=2.872, TKN=1028.0, FSA=235.0, alk=90.0, pH=5.20),
    10: dict(Q=1.40, COD=40.721, VFA=1.961, TKN=1100.0, FSA=203.0, alk=81.0, pH=5.34),
    7: dict(Q=2.00, COD=43.286, VFA=1.871, TKN=1105.0, FSA=196.0, alk=80.0, pH=5.34),
}

#: Effluent COD and VFA (g COD/L), ammonium (mg N/L), alkalinity (mg CaCO3/L),
#: pH, gas (L/d at 20 degC), methane share, printed COD balance (%).
MEASURED = {
    20: dict(COD=19.005, VFA=0.023, FSA=511.0, alk=2066.0, pH=7.15, gas=11.053, CH4=0.633, balance=107.3),
    15: dict(COD=19.969, VFA=0.027, FSA=404.0, alk=1994.0, pH=7.14, gas=13.958, CH4=0.636, balance=106.9),
    12: dict(COD=18.678, VFA=0.028, FSA=430.0, alk=2072.0, pH=7.20, gas=16.696, CH4=0.633, balance=109.1),
}

TEST_MEASURED = {
    10: dict(COD=20.521, VFA=0.028, FSA=404.0, alk=1951.0, pH=7.11, gas=20.070, CH4=0.621, balance=108.6),
    7: dict(COD=23.637, VFA=0.050, FSA=511.0, alk=1882.0, pH=7.12, gas=27.932, CH4=0.632, balance=108.4),
}

#: L of gas per mol at 20 degC and 1 atm, and g COD per mol of methane.
MOLAR_VOLUME_20C = 24.055
COD_PER_MOL_CH4 = 64.0


def methane_cod(measured):
    """The measured methane as g COD/d."""
    return measured["gas"] * measured["CH4"] / MOLAR_VOLUME_20C * COD_PER_MOL_CH4
