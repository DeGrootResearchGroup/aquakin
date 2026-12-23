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
import pytest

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
    # Free nitrous acid at 20 degC (``_rate``'s default) through Anthonisen et
    # al. (1976)'s K_a = exp(-2300 / T).
    pH, pKa = 7.5, 2300.0 / (293.15 * np.log(10.0))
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
    # theta^(T - 293.15), theta = exp(0.094) = 1.098560. The ND pathway's free
    # nitrous acid also moves with temperature (Anthonisen et al. 1976's
    # K_a = exp(-2300 / T)), so its switch is divided out.
    conc = {"SO2": 0.6, "SNH4": 30.0, "SNO2": 20.0, "SNH2OH": 1.0, "SNO": 0.01,
            "XAOB": 100.0}
    factor = 1.098560 ** (288.15 - 293.15)
    K_fna = default_param(asm3_2step_n2o, "K_HNO2_AOB")

    def fna_switch(T):
        fna = 20.0 / (1.0 + np.exp(-2300.0 / T) * 10.0**7.5)
        return fna / (fna + K_fna)

    for name, extra in ((_NN, 1.0), (_ND, fna_switch(288.15) / fna_switch(293.15))):
        r20 = _rate(asm3_2step_n2o, name, conc, T=293.15)
        r15 = _rate(asm3_2step_n2o, name, conc, T=288.15)
        assert r20 > 0.0
        np.testing.assert_allclose(r15 / r20, factor * extra, rtol=1e-10)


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


@pytest.mark.parametrize("name", ["asm3_2step_n2o", "asm3_2step_n2o_nhx"])
@pytest.mark.parametrize("T_celsius", [10.0, 20.0, 28.0])
def test_nd_pathway_uses_anthonisen_free_nitrous_acid(name, T_celsius):
    """The ND N2O rate at pH 7.5 is Pocquet (2016)'s, with the free nitrous acid
    of Anthonisen et al. (1976), HNO2 = NO2 / (1 + exp(-2300 / T) 10^pH), and
    the growth-rate temperature factor exp(0.094 (T - 20)).

    At the DO where the Haldane factor is 1, the rate is
    q_HAO eta_ND NH2OH/(K + NH2OH) HNO2/(K + HNO2) X. The model writes the
    factor's theta to six decimals (1.098560 for 1.0985597), within 3e-6 of the
    published one at 10 degC. A fixed pKa of 3.4 gives 25 % less free nitrous
    acid at 10 degC, 1.7 % less at 20 degC and 21 % more at 28 degC.
    """
    net = aquakin.load_model(name)
    T = T_celsius + 273.15
    do_star = np.sqrt(default_param(net, "K_O2_AOB_ND") * default_param(net, "KI_O2_AOB"))
    conc = {"SO2": do_star, "SNH4": 30.0, "SNO2": 20.0, "SNH2OH": 1.0, "SNO": 0.01,
            "XAOB": 100.0}
    hno2 = 20.0 / (1.0 + np.exp(-2300.0 / T) * 10.0**7.5)
    K_fna, K_oh = default_param(net, "K_HNO2_AOB"), default_param(net, "K_NH2OH_AOB")
    expected = (default_param(net, "q_AOB_HAO") * np.exp(0.094 * (T_celsius - 20.0))
                * default_param(net, "eta_AOB_ND") * 1.0 / (K_oh + 1.0)
                * hno2 / (K_fna + hno2) * 100.0)
    np.testing.assert_allclose(_rate(net, _ND, conc, T=T), expected, rtol=1e-5)


def test_setting_the_old_fixed_pka_is_refused(asm3_2step_n2o):
    """pKa_HNO2 is now computed from the temperature, so setting it (or fitting
    it) gets the library's usual unknown-parameter error."""
    with pytest.raises(KeyError, match="Unknown parameter 'pKa_HNO2'"):
        asm3_2step_n2o.parameter_values({"pKa_HNO2": 3.4})
