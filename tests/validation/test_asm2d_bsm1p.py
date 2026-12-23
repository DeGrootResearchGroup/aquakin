"""Validation: the shipped ``asm2d`` against the plain-ASM2d steady states of
the BSM1-P benchmark plant (Gernaey & Jorgensen 2004, Fig. 5).

Gernaey & Jorgensen (2004) extend BSM1 to combined N and P removal: seven
tanks in series (two anaerobic of 500 and 750 m3, two anoxic of 750 m3, three
aerobic of 1333 m3), the BSM1 ten-layer settler (1500 m2, 4 m, fed in the 6th
layer from the bottom), the nitrate recycle (55,338 m3/d) from tank 7 to tank
3, the return sludge (18,446 m3/d) from the underflow to tank 1, the waste
sludge Qws from the underflow, and a dissolved-oxygen saturation of 8 g/m3
(pp. 358-359, Fig. 1, Table 1). For Fig. 5 (p. 366) they ran the plant open
loop to steady state with kLa 10, 10 and 3.5 1/h in tanks 5-7 (p. 365), the
flow-weighted dry-weather influent "Dry 1" (Table 4) and the 15 degC kinetic
parameters of Table 3, sweeping Qws from 250 to 450 m3/d, with plain ASM2d
(the stars) and two modified versions; only the stars are this model.

The plant here is ``build_a2o``'s flowsheet, which has that layout, with the
BSM1-P recycles, wastage and temperature, and through its spec the first
tank's 500 m3, the kLa and the Dry 1 influent. Table 3 lists the 15 degC values
of exactly the twelve rate constants the model corrects for temperature; the
paper ran those values, so they are set here (the shipped correction gives the
same values to Table 3's rounding except the nitrifiers' maximum growth rate,
0.59 against 0.61 1/d, and decay rate, 0.087 against 0.09 1/d).

Fig. 5 is a raster image. Its points were read from the PDF's embedded image
(3763 x 4502 px): the axes from the frame and tick marks, each star's centre
from its marker outline (the centre of a point-up pentagram lies one outer
radius below its top), at the Qws the paper ran, which is exact. The marker
centres are located to about 2 px, so a modelled value must agree within the
value 2 px stand for on that panel's axis; the paper states no precision of
its own.

What does not match within that, and is therefore not asserted here (reported
in #1630, at Qws 250, 400 and 450 m3/d): the effluent ammonium is 11-13 % high
(4.77, 10.18, 13.27 g N/m3 against ``EFFLUENT_NH4``); the effluent phosphate
1.9-7.6 % low (7.30, 7.56, 6.93 g P/m3 against ``EFFLUENT_PO4``); the
phosphate in tank 2 2.0-5.8 % high (15.89, 12.65, 12.89 against 15.57, 11.99,
12.18); the nitrate in tank 1 2.6-4.3 % low; the suspended solids in tank 7
0.4-1.3 % high (4901, 3459, 3205 against 4880, 3424, 3165 g/m3). The effluent
ammonium is the most sensitive of these: it sits near the nitrifiers' washout,
where Table 3's 3 % higher maximum growth rate alone moves it by 9 %, so a
small difference between the two implementations is amplified there.

Brun et al. (2002), the other published ASM2d plant study, cannot be compared
fairly: its influent was not measured on line, and its dynamics were built from
diurnal patterns recorded outside the study period (not published) and fitted
to the ammonium in the second reactor, with fertilizer, phosphate and substrate
additions on given weekdays; its model is a modified ASM2d (pp. 4114-4115).

References
----------
Brun, R., Kuhni, M., Siegrist, H., Gujer, W. & Reichert, P. (2002). Practical
identifiability of ASM2d parameters - systematic selection and tuning of
parameter subsets. Water Research 36(16), 4113-4127.

Gernaey, K.V. & Jorgensen, S.B. (2004). Benchmarking combined biological
phosphorus and nitrogen removal wastewater treatment processes. Control
Engineering Practice 12(3), 357-373.
"""

import numpy as np
import pytest

from aquakin.plant import Plant
from aquakin.plant.a2o import a2o_influent, build_a2o

pytestmark = pytest.mark.validation

T_K = 288.15  # 15 degC (Table 3)
Q_IN = 18446.33  # m3/d, Dry 1 (Table 4)
NITRATE_RECYCLE_RATIO = 3.0  # 300 % of the influent flow (p. 359)
RETURN_SLUDGE_RATIO = 1.0  # 100 % of the influent flow (p. 359)
TANK_1_VOLUME = 500.0  # m3 (Table 1)
#: kLa (1/d) of tanks 5, 6 and 7 for the steady states (p. 365: 10, 10, 3.5 1/h).
KLA = {"aer1": 240.0, "aer2": 240.0, "aer3": 84.0}
#: Table 4, "Dry 1", in the model's units (alkalinity 7 mol/m3 in kmol/m3).
DRY_1 = {
    "SF": 41.70, "SA": 27.80, "SI": 30.00, "SNH4": 40.03, "SPO4": 9.01, "SALK": 0.007,
    "XI": 51.20, "XS": 202.32, "XH": 28.17, "XTSS": 215.49,
}
#: Table 3: the 15 degC values (1/d) of the temperature-dependent rate constants.
TABLE_3 = {
    "Kh": 2.46, "muH": 4.23, "qfe": 2.11, "bH": 0.28, "qPHA": 2.46, "qPP": 1.23,
    "muPAO": 0.82, "bPAO": 0.14, "bPP": 0.14, "bPHA": 0.14, "muAUT": 0.61, "bAUT": 0.09,
}

#: Fig. 5 (p. 366), panel (e): the effluent suspended solids (g/m3) of the
#: ASM2d stars at Qws = 250, 400 and 450 m3/d.
QWS = (250.0, 400.0, 450.0)
EFFLUENT_TSS = {250.0: 15.364, 400.0: 12.831, 450.0: 12.352}
#: 2 px on panel (e)'s axis: 50 g/m3 over 1253 px.
EFFLUENT_TSS_ABS = 2.0 * 50.0 / 1253.0
#: Fig. 5 (p. 366): the effluent ammonium (g N/m3) and phosphate (g P/m3) of
#: the ASM2d stars, read the same way; not asserted (module docstring).
EFFLUENT_NH4 = {250.0: 4.30, 400.0: 9.02, 450.0: 11.94}
EFFLUENT_PO4 = {250.0: 7.45, 400.0: 8.02, 450.0: 7.51}


def bsm1p_plant(model, qws):
    """The BSM1-P plant at waste-sludge flow ``qws`` (m3/d)."""
    plant = build_a2o(
        model,
        Q_avg=Q_IN,
        wastage_flow=qws,
        internal_recycle_ratio=NITRATE_RECYCLE_RATIO,
        ras_ratio=RETURN_SLUDGE_RATIO,
        conditions={"T": T_K},
    )
    plant.add_influent("feed", a2o_influent(model), to=plant.influent_endpoint)
    spec = plant.to_spec()
    units = spec["units"]
    units["anaer1"]["volume"] = TANK_1_VOLUME
    for tank, kla in KLA.items():
        units[tank]["aeration"]["kla"] = kla
    units["feed"].update(Q=Q_IN, T=T_K, composition=DRY_1)
    return Plant.from_spec(spec)


def table_3_parameters(plant, model):
    """The plant's parameters with Table 3's 15 degC rate constants: each set
    at 20 degC so that the model's own correction gives Table 3's value."""
    corrected = {index: (ln_theta, ref_T) for index, ln_theta, ref_T, _ in model.temperature_corrections}
    assert {model.param_index[name] for name in TABLE_3} == set(corrected)
    params = plant.default_parameters()
    for name, value_15 in TABLE_3.items():
        ln_theta, ref_T = corrected[model.param_index[name]]
        value_ref = value_15 * np.exp(ln_theta * (ref_T - T_K))
        params = params.at[plant.parameter_index(f"{model.name}.{name}")].set(value_ref)
    return params


def steady_state_effluents(model, qws_values=QWS):
    """The effluent stream of the BSM1-P steady state at each waste-sludge flow
    in ``qws_values`` (m3/d), with Table 3's rate constants."""
    effluent = {}
    for qws in qws_values:
        plant = bsm1p_plant(model, qws)
        params = table_3_parameters(plant, model)
        steady = plant.steady_state(params, tol=1e-8)
        assert bool(steady.converged)
        streams = plant.outputs_at(0.0, steady.state, params)
        effluent[qws] = streams[tuple(plant.effluent_endpoint.split("."))]
    return effluent


@pytest.fixture(scope="module")
def steady_states(asm2d):
    """The effluent of each steady state."""
    return steady_state_effluents(asm2d)


@pytest.mark.validates(
    "asm2d",
    source="Gernaey & Jorgensen 2004, BSM1-P, Fig. 5 and Table 3",
    against="benchmark",
    parameters="published",
)
@pytest.mark.parametrize("qws", QWS)
def test_effluent_suspended_solids_match(steady_states, qws):
    """The effluent suspended solids are within 2 px of panel (e)'s star."""
    effluent = steady_states[qws]
    modelled = float(effluent.C[effluent.model.species.index("XTSS")])
    assert modelled == pytest.approx(EFFLUENT_TSS[qws], abs=EFFLUENT_TSS_ABS)
