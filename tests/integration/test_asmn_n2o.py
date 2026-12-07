"""The asmn_n2o model: ASMN (Hiatt & Grady 2008) with the two-pathway AOB N2O
model of Pocquet et al. (2016).

Checks the structure, COD/N/charge closure against the model's own declared
composition, the four-step heterotrophic denitrification (N2O produced and then
consumed to N2), and the published forms of the AOB kinetics: ammonia oxidation
on free ammonia, and the ND-pathway oxygen term peaking at exactly 1 at
SO = sqrt(K_O2_AOB_ND * KI_O2_AOB). Ends with the AD check that ``jax.grad``
flows through a solve without NaNs.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin

_ZERO_IC = dict(SI=0.0, SS=0.0, XI=0.0, XS=0.0, XB_H=0.0, XB_AOB=0.0, XB_NOB=0.0,
                XP=0.0, SO=0.0, SNO3=0.0, SNO2=0.0, SNO=0.0, SN2O=0.0, SN2=0.0,
                SNH=0.0, SNH2OH=0.0, SND=0.0, XND=0.0, SALK=5.0)


@pytest.fixture(scope="module")
def net():
    return aquakin.load_model("asmn_n2o")


def _C(net, **overrides):
    return net.concentrations({**_ZERO_IC, **overrides})


def _rate(net, name, C, pH=7.5, T=293.15, params=None):
    p = net.default_parameters() if params is None else params
    cond = {"T": jnp.array([T]), "pH": jnp.array([pH])}
    return float(net.rates(C, p, cond, 0)[net.reaction_names.index(name)])


def _batch(net, ic, t_end, pH=7.5, n=7):
    r = aquakin.BatchReactor(net, aquakin.SpatialConditions.uniform(T=293.15, pH=pH))
    return r.solve(_C(net, **ic), params=net.default_parameters(),
                   t_span=(0.0, t_end), t_eval=jnp.linspace(0.0, t_end, n))


def test_structure(net):
    # ASMN R1-R16 minus R9 (replaced by Pocquet's five AOB processes): 15 + 5.
    assert net.n_species == 19
    assert net.n_reactions == 20
    for s in ("SNO3", "SNO2", "SNO", "SN2O", "SN2", "SNH2OH", "XB_AOB", "XB_NOB"):
        assert s in net.species, s
    assert set(net.conditions_required) == {"T", "pH"}


def test_conserves_cod_nitrogen_and_charge(net):
    assert net.check_conservation(tol=1e-9) == []


def test_conservation_holds_under_yield_calibration(net):
    p = net.default_parameters()
    for name, value in (("Y_H", 0.5), ("eta_Y", 0.7), ("Y_AOB", 0.25), ("Y_NOB", 0.1)):
        p = p.at[net.param_index[name]].set(value)
    assert net.check_conservation(tol=1e-9, params=p) == []


def test_denitrification_passes_through_n2o_to_n2(net):
    sol = _batch(net, dict(SS=200.0, SNO3=20.0, XB_H=1000.0), t_end=0.3)
    n2o = np.asarray(sol.C_named("SN2O"))
    no = np.asarray(sol.C_named("SNO"))
    n2 = np.asarray(sol.C_named("SN2"))
    # NO and N2O build up as intermediates, then are reduced away.
    assert n2o.max() > 1e-3 and no.max() > 1e-3
    assert n2o[-1] < 1e-3 and no[-1] < 1e-3
    # Nitrate ends as N2 (less the N assimilated into new biomass).
    assert n2[-1] > 15.0


def test_anoxic_n2o_reduction_inhibited_by_no(net):
    # ASMN R5: NO inhibits N2O reduction noncompetitively (KI5NO = 0.075).
    C_clean = _C(net, SS=100.0, XB_H=1000.0, SN2O=5.0, SNH=5.0)
    C_no = _C(net, SS=100.0, XB_H=1000.0, SN2O=5.0, SNH=5.0, SNO=0.075)
    r_clean = _rate(net, "R5_anoxic_growth_heterotrophs_N2O_to_N2", C_clean)
    r_no = _rate(net, "R5_anoxic_growth_heterotrophs_N2O_to_N2", C_no)
    assert r_no == pytest.approx(0.5 * r_clean, rel=1e-9)


def test_ammonia_oxidation_is_on_free_ammonia(net):
    # Pocquet process 1 is Monod in free NH3 (K_NH3_AOB = 0.2 g N/m3). At pH 7
    # and 20 degC only ~0.4% of total ammonia is NH3, so 2 g N/m3 total is far
    # from saturating and the rate rises steeply with pH.
    C = _C(net, SNH=2.0, SO=8.0, XB_AOB=100.0)
    name = "AOB_1_NH3_oxidation_to_NH2OH"
    r7, r8 = _rate(net, name, C, pH=7.0), _rate(net, name, C, pH=8.0)
    assert r8 > 5.0 * r7
    # Closed form at pH 7: free fraction 1 / (1 + 10^(pKa - pH)), pKa = 6344/(T ln 10).
    pka = 6344.0 / (293.15 * np.log(10.0))
    fa = 2.0 / (1.0 + 10.0 ** (pka - 7.0))
    expected = (0.78 / 0.15) * 8.0 / (8.0 + 1.0) * fa / (fa + 0.2) * 100.0
    assert r7 == pytest.approx(expected, rel=1e-6)


def test_nd_pathway_oxygen_term_peaks_at_one(net):
    # Pocquet Table 3: f(SO2) = SO2 / (K + (1 - 2 sqrt(K/KI)) SO2 + SO2^2/KI)
    # has its maximum of exactly 1 at SO2 = sqrt(K * KI).
    name = "AOB_5_N2O_production_ND_pathway"
    so_peak = np.sqrt(0.5 * 0.8)

    def nd(so):
        return _rate(net, name, _C(net, SNH2OH=1e6, SNO2=1e6, SO=so, XB_AOB=1.0))

    peak = nd(so_peak)
    # The rate is q_HAO * eta_ND * (NH2OH and FNA saturations) * f(SO2), f = 1 here.
    fna = 1e6 / (1.0 + 10.0 ** (7.5 - 2300.0 / (293.15 * np.log(10.0))))
    saturation = 1e6 / (1e6 + 0.9) * fna / (fna + 0.004)
    assert peak == pytest.approx((0.78 / 0.15) * 0.25 * saturation, rel=1e-9)
    assert nd(0.3) < peak and nd(2.0) < peak and nd(0.05) < nd(0.3)


def test_nd_pathway_rises_with_nitrite(net):
    name = "AOB_5_N2O_production_ND_pathway"
    rates = [_rate(net, name, _C(net, SNH2OH=1.0, SNO2=no2, SO=0.6, XB_AOB=100.0))
             for no2 in (5.0, 20.0, 80.0)]
    assert rates[0] < rates[1] < rates[2]


def test_nitrification_produces_n2o(net):
    sol = _batch(net, dict(SNH=20.0, SNO2=10.0, SO=8.0, XB_AOB=200.0, XB_NOB=50.0),
                 t_end=0.02, pH=7.5)
    n2o = np.asarray(sol.C_named("SN2O"))
    assert np.all(np.isfinite(n2o))
    assert n2o[-1] > 0.0
    assert np.asarray(sol.C_named("SNH"))[-1] < 20.0


def test_grad_through_solve_is_finite(net):
    r = aquakin.BatchReactor(net, aquakin.SpatialConditions.uniform(T=293.15, pH=7.5))
    C0 = _C(net, SNH=20.0, SNO2=10.0, SO=2.0, XB_AOB=200.0, XB_NOB=50.0,
            SS=50.0, XB_H=500.0)
    i_nd = net.param_index["eta_ND"]

    def final_n2o(p):
        sol = r.solve(C0, params=p, t_span=(0.0, 0.02), t_eval=jnp.array([0.02]))
        return sol.C_named("SN2O")[-1]

    g = jax.grad(final_n2o)(net.default_parameters())
    assert np.all(np.isfinite(np.asarray(g)))
    assert float(g[i_nd]) > 0.0
