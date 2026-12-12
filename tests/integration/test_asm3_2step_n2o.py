"""The asm3_2step_n2o model: asm3_2step with the two-pathway AOB N2O model of
Pocquet et al. (2016).

Checks that the AOB nitritation step is replaced by the electron-pathway
metabolism (NH4 -> NH2OH -> NO -> NO2) with N2O production, and that the model
reproduces Pocquet's headline trends: N2O rises with nitrite (free nitrous acid
stimulates the ND pathway) and peaks at intermediate dissolved oxygen (the
Haldane DO term, maximum 1 at sqrt(K * KI)), and that AMO is Monod in free
ammonia. COD/N/charge closure is covered by test_asm_continuity.py.
"""
import jax.numpy as jnp
import numpy as np

import aquakin
from tests.helpers import default_param


def _final_n2o(net, DO, no2, pH=7.5, t_end=0.3):
    cond = aquakin.SpatialConditions.uniform(T=293.15, pH=pH)
    r = aquakin.BatchReactor(net, cond)
    C0 = net.concentrations({"SO2": DO, "SNH4": 30.0, "SNO2": no2, "XAOB": 100.0,
                             "XNOB": 0.0, "XH": 0.0, "XSTO": 0.0, "SS": 0.0,
                             "SALK": 0.05})
    sol = r.solve(C0, params=net.default_parameters(), t_span=(0.0, t_end),
                  t_eval=jnp.linspace(0.0, t_end, 11))
    return np.asarray(sol.C_named("SN2O"))


def test_n2o_is_produced_during_nitritation(asm3_2step_n2o):
    n2o = _final_n2o(asm3_2step_n2o, DO=200.0, no2=20.0)
    assert n2o[-1] > 0.0
    assert np.all(np.isfinite(n2o))


def test_n2o_rises_with_nitrite(asm3_2step_n2o):
    # Pocquet Fig 3 / Table 1: more nitrite -> more free nitrous acid -> more
    # N2O via the ND pathway (DO held high so the comparison is clean).
    low = _final_n2o(asm3_2step_n2o, DO=200.0, no2=5.0)[-1]
    mid = _final_n2o(asm3_2step_n2o, DO=200.0, no2=20.0)[-1]
    high = _final_n2o(asm3_2step_n2o, DO=200.0, no2=80.0)[-1]
    assert low < mid < high


def _rate(net, name, conc, pH=7.5, T=293.15):
    """One reaction rate at a single state (no integration)."""
    cond = aquakin.SpatialConditions.uniform(T=T, pH=pH)
    C = net.concentrations(conc)
    r = net.rates(C, net.default_parameters(), cond.fields, 0)
    return float(r[net.reaction_names.index(name)])


_ND = "AOB_N2O_production_ND_pathway"
_AMO = "AOB_NH3_oxidation_to_NH2OH"


def _f_do_nd(net, DO):
    # Recover the ND-pathway DO factor from the rate by dividing out the
    # hydroxylamine, free-nitrous-acid and biomass factors.
    conc = {"SO2": DO, "SNH4": 30.0, "SNO2": 20.0, "SNH2OH": 1.0, "XAOB": 100.0}
    pH, pKa = 7.5, default_param(net, "pKa_HNO2")
    fna = 20.0 / (1.0 + 10.0 ** (pH - pKa))
    K_fna = default_param(net, "K_HNO2_AOB")
    K_oh = default_param(net, "K_NH2OH_AOB")
    pre = (default_param(net, "q_AOB_HAO") * default_param(net, "eta_AOB_ND") * 1.0 / (1.0 + K_oh)
           * fna / (fna + K_fna)
           * 100.0)
    return _rate(net, _ND, conc, pH=pH) / pre


def test_nd_do_term_peaks_at_one(asm3_2step_n2o):
    # Pocquet (2016) Table 3: the Haldane-type ND DO factor reaches exactly 1 at
    # DO = sqrt(K_O2_AOB_ND * KI_O2_AOB), and is smaller on either side.
    do_star = np.sqrt(default_param(asm3_2step_n2o, "K_O2_AOB_ND") * default_param(asm3_2step_n2o, "KI_O2_AOB"))
    f_star = _f_do_nd(asm3_2step_n2o, do_star)
    np.testing.assert_allclose(f_star, 1.0, rtol=1e-10)
    for DO in (0.05, 0.3, 1.0, 2.0, 8.0):
        assert _f_do_nd(asm3_2step_n2o, DO) < f_star


def test_nd_n2o_peaks_at_intermediate_do(asm3_2step_n2o):
    # N2O production via ND rises as DO falls to the peak, then decreases
    # toward zero DO.
    high = _f_do_nd(asm3_2step_n2o, 5.0)
    mid = _f_do_nd(asm3_2step_n2o, 0.6)
    low = _f_do_nd(asm3_2step_n2o, 0.02)
    assert mid > high
    assert mid > low


def test_amo_is_monod_in_free_ammonia(asm3_2step_n2o):
    # AMO uses free ammonia (NH3), not total ammonium: at fixed total SNH4 a
    # higher pH raises NH3 and the AMO rate, and the rate matches the
    # free-ammonia Monod term with pKa = 6344 / T.
    conc = {"SO2": 8.0, "SNH4": 5.0, "XAOB": 100.0}
    T = 293.15
    r_low = _rate(asm3_2step_n2o, _AMO, conc, pH=7.0, T=T)
    r_high = _rate(asm3_2step_n2o, _AMO, conc, pH=8.0, T=T)
    assert r_high > 2.0 * r_low
    pKa = 6344.0 / (T * np.log(10.0))
    for pH, r in ((7.0, r_low), (8.0, r_high)):
        s_nh3 = 5.0 / (1.0 + 10.0 ** (pKa - pH))
        K = default_param(asm3_2step_n2o, "K_NH3_AOB")
        expected = (default_param(asm3_2step_n2o, "q_AOB_AMO") * 8.0 / (8.0 + default_param(asm3_2step_n2o, "K_O2_AOB_1"))
                    * s_nh3 / (s_nh3 + K) * 100.0)
        np.testing.assert_allclose(r, expected, rtol=1e-10)


_NN = "AOB_N2O_production_NN_pathway"


def test_n2o_rates_follow_the_hao_rate_with_temperature(asm3_2step_n2o):
    # Pocquet (2016) Table 5: each N2O rate is the HAO rate times a reduction
    # factor, so both scale with temperature as q_AOB_HAO does: by
    # theta^(T - 293.15), theta = exp(0.094) = 1.098566.
    conc = {"SO2": 0.6, "SNH4": 30.0, "SNO2": 20.0, "SNH2OH": 1.0, "SNO": 0.01,
            "XAOB": 100.0}
    factor = 1.098566 ** (288.15 - 293.15)
    for name in (_NN, _ND):
        r20 = _rate(asm3_2step_n2o, name, conc, T=293.15)
        r15 = _rate(asm3_2step_n2o, name, conc, T=288.15)
        assert r20 > 0.0
        np.testing.assert_allclose(r15 / r20, factor, rtol=1e-10)


def test_n2o_rates_are_the_hao_rate_times_the_reduction_factors(asm3_2step_n2o):
    # At the reference temperature the NN rate is q_AOB_HAO * eta_AOB_NN times
    # its hydroxylamine and NO Monod terms and the biomass (Pocquet Table 3, 5).
    conc = {"SO2": 0.6, "SNH4": 30.0, "SNH2OH": 1.0, "SNO": 0.01, "XAOB": 100.0}
    expected = (default_param(asm3_2step_n2o, "q_AOB_HAO") * default_param(asm3_2step_n2o, "eta_AOB_NN")
                * 1.0 / (1.0 + default_param(asm3_2step_n2o, "K_NH2OH_AOB"))
                * 0.01 / (0.01 + default_param(asm3_2step_n2o, "K_NO_AOB_NN")) * 100.0)
    np.testing.assert_allclose(_rate(asm3_2step_n2o, _NN, conc), expected, rtol=1e-10)


def test_free_nitrous_acid_depends_on_pH(asm3_2step_n2o):
    # Free nitrous acid is the acid fraction of nitrite, so a lower pH raises it
    # and drives more ND-pathway N2O at the same nitrite level.
    n2o_low_pH = _final_n2o(asm3_2step_n2o, DO=200.0, no2=20.0, pH=6.5)[-1]
    n2o_high_pH = _final_n2o(asm3_2step_n2o, DO=200.0, no2=20.0, pH=8.0)[-1]
    assert n2o_low_pH > n2o_high_pH
