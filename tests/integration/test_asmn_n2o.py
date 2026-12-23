"""The asmn_n2o model: ASMN (Hiatt & Grady 2008) with the two-pathway AOB N2O
model of Pocquet et al. (2016).

Checks the structure, COD/N/charge closure against the model's own declared
composition, the four-step heterotrophic denitrification (N2O produced and then
consumed to N2), and the published forms of the AOB kinetics: ammonia
oxidation on free ammonia by ASMN process R9 (substrate and FNA inhibition,
and the steady-state ammonia of a nitrifying chemostat), and the ND-pathway
oxygen term peaking at exactly 1 at SO = sqrt(K_O2_AOB_ND * KI_O2_AOB). Ends with the AD check that ``jax.grad``
through a solve matches a central finite difference.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import Aeration, CSTRUnit, Plant
from aquakin.plant.influent import InfluentSeries
from tests.finite_difference import central_fd

_ZERO_IC = dict(SI=0.0, SS=0.0, XI=0.0, XS=0.0, XB_H=0.0, XB_AOB=0.0, XB_NOB=0.0,
                XP=0.0, SO=0.0, SNO3=0.0, SNO2=0.0, SNO=0.0, SN2O=0.0, SN2=0.0,
                SNH=0.0, SNH2OH=0.0, SND=0.0, XND=0.0, SALK=5.0)


def _C(asmn_n2o, **overrides):
    return asmn_n2o.concentrations({**_ZERO_IC, **overrides})


def _rate(asmn_n2o, name, C, pH=7.5, T=293.15, params=None):
    p = asmn_n2o.default_parameters() if params is None else params
    cond = {"T": jnp.array([T]), "pH": jnp.array([pH])}
    return float(asmn_n2o.rates(C, p, cond, 0)[asmn_n2o.reaction_names.index(name)])


def _batch(asmn_n2o, ic, t_end, pH=7.5, n=7):
    r = aquakin.BatchReactor(asmn_n2o, aquakin.SpatialConditions.uniform(T=293.15, pH=pH))
    return r.solve(_C(asmn_n2o, **ic), params=asmn_n2o.default_parameters(),
                   t_span=(0.0, t_end), t_eval=jnp.linspace(0.0, t_end, n))


def test_structure(asmn_n2o):
    # ASMN R1-R16 minus R9 (replaced by Pocquet's five AOB processes): 15 + 5.
    assert asmn_n2o.n_species == 19
    assert asmn_n2o.n_reactions == 20
    for s in ("SNO3", "SNO2", "SNO", "SN2O", "SN2", "SNH2OH", "XB_AOB", "XB_NOB"):
        assert s in asmn_n2o.species, s
    assert set(asmn_n2o.conditions_required) == {"T", "pH"}


def test_conserves_cod_nitrogen_and_charge(asmn_n2o):
    assert asmn_n2o.check_conservation(atol=1e-9, rtol=0) == []


def test_conservation_holds_under_yield_calibration(asmn_n2o):
    p = asmn_n2o.default_parameters()
    for name, value in (("Y_H", 0.5), ("eta_Y", 0.7), ("Y_AOB", 0.25), ("Y_NOB", 0.1)):
        p = p.at[asmn_n2o.param_index[name]].set(value)
    assert asmn_n2o.check_conservation(atol=1e-9, rtol=0, params=p) == []


def test_conservation_holds_at_perturbed_nitrogen_contents(asmn_n2o):
    # The declared compositions name i_XB and i_XD, so the N balance closes
    # wherever the biomass and debris nitrogen contents are set.
    p = asmn_n2o.default_parameters()
    for name, value in (("i_XB", 0.07), ("i_XD", 0.05)):
        p = p.at[asmn_n2o.param_index[name]].set(value)
    assert asmn_n2o.check_conservation(atol=1e-9, rtol=0, params=p) == []


@pytest.mark.parametrize("keyword", ["TKN", "TN"])
def test_nitrogen_channels_follow_the_nitrogen_content_parameters(asmn_n2o, keyword):
    """The TKN / TN weight of each biomass species moves one-for-one with i_XB,
    and that of the debris XP and the inert organics XI with i_XD, and nothing
    else does."""
    from aquakin.plant.measures import measure_map

    m = measure_map(asmn_n2o, [keyword])
    idx = asmn_n2o.species_index
    assert {"i_XB", "i_XD"} <= set(m.params)
    dW_XB = m.dW[m.params.index("i_XB"), :, 0]
    dW_XD = m.dW[m.params.index("i_XD"), :, 0]
    expected_XB = np.zeros(asmn_n2o.n_species)
    for s in ("XB_H", "XB_AOB", "XB_NOB"):
        expected_XB[idx[s]] = 1.0
    expected_XD = np.zeros(asmn_n2o.n_species)
    expected_XD[idx["XP"]] = expected_XD[idx["XI"]] = 1.0
    np.testing.assert_allclose(dW_XB, expected_XB, rtol=0, atol=1e-12)
    np.testing.assert_allclose(dW_XD, expected_XD, rtol=0, atol=1e-12)
    # At the defaults the weights are the published contents.
    for s in ("XB_H", "XB_AOB", "XB_NOB"):
        assert m.W[idx[s], 0] == pytest.approx(0.086, rel=1e-12)
    assert m.W[idx["XP"], 0] == pytest.approx(0.06, rel=1e-12)
    assert m.W[idx["XI"], 0] == pytest.approx(0.06, rel=1e-12)


def test_denitrification_passes_through_n2o_to_n2(asmn_n2o):
    sol = _batch(asmn_n2o, dict(SS=200.0, SNO3=20.0, SNH=5.0, XB_H=1000.0),
                 t_end=0.3)
    n2o = np.asarray(sol.C_named("SN2O"))
    no = np.asarray(sol.C_named("SNO"))
    n2 = np.asarray(sol.C_named("SN2"))
    # NO and N2O build up as intermediates, then are reduced away.
    assert n2o.max() > 1e-3 and no.max() > 1e-3
    assert n2o[-1] < 1e-3 and no[-1] < 1e-3
    # Nitrate ends as N2 (less the N assimilated into new biomass).
    assert n2[-1] > 15.0


def test_anoxic_n2o_reduction_inhibited_by_no(asmn_n2o):
    # ASMN R5: NO inhibits N2O reduction noncompetitively (KI5NO = 0.075).
    C_clean = _C(asmn_n2o, SS=100.0, XB_H=1000.0, SN2O=5.0, SNH=5.0)
    C_no = _C(asmn_n2o, SS=100.0, XB_H=1000.0, SN2O=5.0, SNH=5.0, SNO=0.075)
    r_clean = _rate(asmn_n2o, "R5_anoxic_growth_heterotrophs_N2O_to_N2", C_clean)
    r_no = _rate(asmn_n2o, "R5_anoxic_growth_heterotrophs_N2O_to_N2", C_no)
    assert r_no == pytest.approx(0.5 * r_clean, rel=1e-9)


def test_ammonia_oxidation_is_on_free_ammonia(asmn_n2o):
    # ASMN process R9 is in free NH3 with K_FA = 0.0075 g N/m3. At pH 7 and
    # 20 degC only ~0.4% of total ammonia is NH3, so 0.1 g N/m3 total is far
    # from saturating and the rate rises steeply with pH.
    C = _C(asmn_n2o, SNH=0.1, SO=8.0, XB_AOB=100.0)
    name = "AOB_1_NH3_oxidation_to_NH2OH"
    r7, r8 = _rate(asmn_n2o, name, C, pH=7.0), _rate(asmn_n2o, name, C, pH=8.0)
    assert r8 > 5.0 * r7
    # Closed form at pH 7: free fraction 1 / (1 + 10^(pKa - pH)), pKa = 6344/(T ln 10);
    # Andrews term FA / (K_FA + FA + FA^2 / KI9FA); no nitrite, so no FNA inhibition.
    pka = 6344.0 / (293.15 * np.log(10.0))
    fa = 0.1 / (1.0 + 10.0 ** (pka - 7.0))
    expected = (0.78 / 0.15) * 8.0 / (8.0 + 0.6) * fa / (0.0075 + fa + fa * fa / 1.0) * 100.0
    assert r7 == pytest.approx(expected, rel=1e-6)


def _amo_rate_of_free_ammonia(asmn_n2o, no2=0.0, pH=8.5):
    """The AMO rate as a function of total ammonia at ``pH`` (DO 2, 100 g COD/m3
    of AOB, nitrite ``no2``), and the free-ammonia share it sees."""
    name = asmn_n2o.reaction_names.index("AOB_1_NH3_oxidation_to_NH2OH")
    i_snh = asmn_n2o.species.index("SNH")
    cond = {"T": jnp.array([293.15]), "pH": jnp.array([pH])}
    p0 = asmn_n2o.default_parameters()
    base = _C(asmn_n2o, SO=2.0, XB_AOB=100.0, SNO2=no2)

    def rate(snh, p=p0):
        return asmn_n2o.rates(base.at[i_snh].set(snh), p, cond, 0)[name]

    share = 1.0 / (1.0 + 10.0 ** (6344.0 / (293.15 * np.log(10.0)) - pH))
    return jax.jit(rate), share


def test_ammonia_oxidation_is_inhibited_by_free_ammonia_and_fna(asmn_n2o):
    """R9's Andrews term peaks where free NH3 = sqrt(K_FA * KI9FA): the rate's
    derivative in ammonia is zero there, and equals the closed form elsewhere.
    FNA at KI9FNA halves the rate."""
    rate, share = _amo_rate_of_free_ammonia(asmn_n2o)
    q = (0.78 / 0.15) * 2.0 / (2.0 + 0.6) * 100.0
    k, ki = 0.0075, 1.0

    def closed_form_slope(snh):
        fa = share * snh
        return q * share * (k - fa * fa / ki) / (k + fa + fa * fa / ki) ** 2

    peak = np.sqrt(k * ki) / share
    assert float(jax.grad(rate)(peak)) == pytest.approx(0.0, abs=1e-9 * q / peak)
    for snh in (0.2 * peak, 5.0 * peak):
        assert float(jax.grad(rate)(snh)) == pytest.approx(closed_form_slope(snh), rel=1e-8)
    # Past the peak more ammonia slows oxidation: at 20 x the peak's free NH3
    # the rate is below half its maximum.
    assert float(rate(20.0 * peak)) < 0.5 * float(rate(peak))

    # FNA inhibition: nitrite giving S_FNA = KI9FNA = 0.1 g N/m3 halves the rate.
    fna_share = 1.0 / (1.0 + 10.0 ** (7.0 - 2300.0 / (293.15 * np.log(10.0))))
    plain, _ = _amo_rate_of_free_ammonia(asmn_n2o, pH=7.0)
    inhibited, _ = _amo_rate_of_free_ammonia(asmn_n2o, no2=0.1 / fna_share, pH=7.0)
    assert float(inhibited(5.0)) == pytest.approx(0.5 * float(plain(5.0)), rel=1e-9)


def test_grad_of_ammonia_oxidation_in_its_inhibition_constant(asmn_n2o):
    """d(AMO rate)/d(KI9FA) by AD equals the closed form q FA^3 / (KI^2 D^2),
    D = K_FA + FA + FA^2 / KI."""
    rate, share = _amo_rate_of_free_ammonia(asmn_n2o)
    p0 = asmn_n2o.default_parameters()
    i_ki = asmn_n2o.param_index["KI9FA"]
    snh = 50.0
    fa = share * snh
    q = (0.78 / 0.15) * 2.0 / (2.0 + 0.6) * 100.0
    d = 0.0075 + fa + fa * fa / 1.0
    g = jax.grad(lambda p: rate(snh, p))(p0)[i_ki]
    assert float(g) == pytest.approx(q * fa**3 / (1.0**2 * d**2), rel=1e-8)


def test_mainstream_nitrification_matches_the_r9_steady_state(asmn_n2o):
    """A chemostat at SRT = HRT = 10 d, DO 2, pH 7, 20 degC (the Hiatt & Grady
    2008 single-CSTR case, Table 6) nitrifies, and its ammonia equals the R9
    closed form: muAOB SO/(K_O + SO) FA/(K_FA + FA + FA^2/KI) = bAOB + 1/SRT,
    which gives 0.916 g N/m3 (H&G report 0.9 flow-weighted under a dynamic
    feed). The previous free-ammonia Monod (K 0.2) washed the AOB out here."""
    plant = Plant("chemostat", time_unit="d")
    plant.add_unit(CSTRUnit(name="tank", model=asmn_n2o, volume=10000.0, input_port_names=["feed"],
                            conditions={"T": 293.15, "pH": 7.0}, aeration=Aeration(do_setpoint=2.0)))
    # H&G print only the influent's biodegradable COD (265) and TKN (40); this
    # split of them is an assumption, which the closed form does not depend on.
    feed = _C(asmn_n2o, SI=30.0, SS=67.8, XI=50.0, XS=197.2, SNH=25.8, SND=5.7, XND=8.5, SALK=7.0)
    plant.add_influent("inf", InfluentSeries(t=jnp.asarray([0.0, 200.0]), Q=jnp.full((2,), 1000.0),
                                             C=jnp.tile(feed, (2, 1)), model=asmn_n2o), to="tank.feed")
    seed = _C(asmn_n2o, XB_H=300.0, XB_AOB=20.0, XB_NOB=10.0, SO=2.0, SNH=2.0, XS=50.0, XI=300.0)
    sol = plant.solve(t_span=(0.0, 150.0), t_eval=jnp.asarray([150.0]), y0=plant.initial_state({"tank": seed}),
                      rtol=1e-6, atol=1e-8)

    need = (0.096 + 0.1) / (0.78 * 2.0 / (2.0 + 0.6))  # the Andrews term's value at steady state
    k, ki = 0.0075, 1.0
    fa = ((1.0 - need) - np.sqrt((1.0 - need) ** 2 - 4.0 * need / ki * need * k)) / (2.0 * need / ki)
    snh = fa * (1.0 + 10.0 ** (6344.0 / (293.15 * np.log(10.0)) - 7.0))
    assert snh == pytest.approx(0.916, abs=5e-4)
    # The two-step model also loses NH2OH to the outflow and the N2O branches,
    # so its AMO term runs ~1.5% above the single-step value: ammonia 2.3% higher.
    assert float(sol.C_named("tank", "SNH")[-1]) == pytest.approx(snh, rel=0.03)
    assert float(sol.C_named("tank", "SNO3")[-1]) > 30.0  # the ammonia went to nitrate


def test_nd_pathway_oxygen_term_peaks_at_one(asmn_n2o):
    # Pocquet Table 3: f(SO2) = SO2 / (K + (1 - 2 sqrt(K/KI)) SO2 + SO2^2/KI)
    # has its maximum of exactly 1 at SO2 = sqrt(K * KI).
    name = "AOB_5_N2O_production_ND_pathway"
    so_peak = np.sqrt(0.5 * 0.8)

    def nd(so):
        return _rate(asmn_n2o, name, _C(asmn_n2o, SNH2OH=1e6, SNO2=1e6, SO=so, XB_AOB=1.0))

    peak = nd(so_peak)
    # The rate is q_HAO * eta_ND * (NH2OH and FNA saturations) * f(SO2), f = 1 here.
    fna = 1e6 / (1.0 + 10.0 ** (7.5 - 2300.0 / (293.15 * np.log(10.0))))
    saturation = 1e6 / (1e6 + 0.9) * fna / (fna + 0.004)
    assert peak == pytest.approx((0.78 / 0.15) * 0.25 * saturation, rel=1e-9)
    assert nd(0.3) < peak and nd(2.0) < peak and nd(0.05) < nd(0.3)


def test_nd_pathway_rises_with_nitrite(asmn_n2o):
    name = "AOB_5_N2O_production_ND_pathway"
    rates = [_rate(asmn_n2o, name, _C(asmn_n2o, SNH2OH=1.0, SNO2=no2, SO=0.6, XB_AOB=100.0))
             for no2 in (5.0, 20.0, 80.0)]
    assert rates[0] < rates[1] < rates[2]


_GROWTH = ["R1_aerobic_growth_heterotrophs", "R2_anoxic_growth_heterotrophs_NO3_to_NO2",
           "R3_anoxic_growth_heterotrophs_NO2_to_NO", "R4_anoxic_growth_heterotrophs_NO_to_N2O",
           "R5_anoxic_growth_heterotrophs_N2O_to_N2", "AOB_2_NH2OH_oxidation_to_NO_growth",
           "R10_growth_NOB", "R11_mixotrophic_growth_NOB"]


def test_anra_supplies_the_nitrogen_growth_takes_up(asmn_n2o):
    """ANRA (R6) runs at f_ANRA times the nitrogen demand in g N/(m3 d): i_XB times
    the growth rates (g COD/(m3 d)) less ammonification (already g N/(m3 d))."""
    C = _C(asmn_n2o, SS=50.0, SO=2.0, SNO3=5.0, SNO2=0.5, SNH=0.05, SNH2OH=0.5,
           SND=0.05, XB_H=1000.0, XB_AOB=100.0, XB_NOB=50.0)
    p0 = asmn_n2o.default_parameters()
    pv = {n: float(p0[i]) for n, i in asmn_n2o.param_index.items()}
    growth = sum(_rate(asmn_n2o, n, C) for n in _GROWTH)
    r14 = _rate(asmn_n2o, "R14_ammonification", C)
    demand = pv["i_XB"] * growth - r14
    assert demand > 0.0  # the state is chosen so ANRA runs
    s3, s2, snh = 5.0, 0.5, 0.05
    expected = (pv["f_ANRA"] * s3 / (pv["K6NO3"] + s3) * pv["KI6NH"] / (pv["KI6NH"] + snh)
                * pv["KI6NO2"] / (pv["KI6NO2"] + s2) * demand)
    assert _rate(asmn_n2o, "R6_ANRA_NO3_to_NO2", C) == pytest.approx(expected, rel=1e-9)


def test_nitrification_produces_n2o(asmn_n2o):
    sol = _batch(asmn_n2o, dict(SNH=20.0, SNO2=10.0, SO=8.0, XB_AOB=200.0, XB_NOB=50.0),
                 t_end=0.02, pH=7.5)
    n2o = np.asarray(sol.C_named("SN2O"))
    assert np.all(np.isfinite(n2o))
    assert n2o[-1] > 0.0
    assert np.asarray(sol.C_named("SNH"))[-1] < 20.0


def test_grad_of_the_n2o_tendency_matches_finite_difference(asmn_n2o):
    """The fast tier's AD check of this model's rates: d(dN2O/dt)/d(eta_ND) and
    d(dN2O/dt)/d(SO), by reverse mode through the model's right-hand side, equal
    central differences (relative step 1e-4, so the difference is good to
    about 1e-8 of a smooth rate). The state is the solve test's start below
    with the hydroxylamine the ND pathway needs (none at its start). The solve
    test differentiates the same rates through a solve: about a minute, so it
    is slow."""
    cond = {"T": jnp.array([293.15]), "pH": jnp.array([7.5])}
    n2o = asmn_n2o.species.index("SN2O")
    C0 = _C(asmn_n2o, SNH=20.0, SNO2=10.0, SO=2.0, XB_AOB=200.0, XB_NOB=50.0,
            SS=50.0, XB_H=500.0, SNH2OH=0.5)
    p0 = asmn_n2o.default_parameters()
    i_nd = asmn_n2o.param_index["eta_ND"]
    i_so = asmn_n2o.species.index("SO")

    # Compiled once: the model's rates run op by op take seconds per call.
    tendency = jax.jit(lambda p, C: asmn_n2o.dCdt(C, p, cond, 0)[n2o])
    by_p, by_c = jax.jit(jax.grad(tendency, (0, 1)))(p0, C0)
    g_p, g_c = float(by_p[i_nd]), float(by_c[i_so])
    assert g_p > 0.0  # more ND-pathway N2O
    assert g_p == pytest.approx(central_fd(lambda p: tendency(p, C0), p0, i_nd), rel=1e-6)
    assert g_c == pytest.approx(central_fd(lambda C: tendency(p0, C), C0, i_so), rel=1e-6)


@pytest.mark.slow  # over 4096 steps at rtol 1e-10 and a minute of compile and solve
def test_grad_through_solve_matches_finite_difference(asmn_n2o):
    """d(final N2O)/d(eta_ND) by reverse mode through the solve equals a central
    finite difference of the same solve, and is positive (more ND-pathway N2O).
    The batch is unaerated, so it ends while oxygen remains (about 3 minutes):
    the ND pathway stops at zero oxygen, and over a longer, anoxic run the
    sign is set by the other pathways' small responses, not by ND.
    Slow; the rates' gradient is checked in the fast tier above."""
    r = aquakin.BatchReactor(
        asmn_n2o, aquakin.SpatialConditions.uniform(T=293.15, pH=7.5),
        settings=aquakin.SolverSettings(rtol=1e-10, atol=1e-12))
    C0 = _C(asmn_n2o, SNH=20.0, SNO2=10.0, SO=2.0, XB_AOB=200.0, XB_NOB=50.0,
            SS=50.0, XB_H=500.0)
    i_nd = asmn_n2o.param_index["eta_ND"]

    def final_n2o(p):
        sol = r.solve(C0, params=p, t_span=(0.0, 0.002), t_eval=jnp.array([0.002]))
        return sol.C_named("SN2O")[-1]

    p0 = asmn_n2o.default_parameters()
    g = jax.grad(final_n2o)(p0)
    fd = central_fd(final_n2o, p0, i_nd, rel_step=1e-3)
    assert float(g[i_nd]) > 0.0
    # The solve's rtol 1e-10 over a 1e-3 step leaves the difference good to ~1e-6.
    assert float(g[i_nd]) == pytest.approx(fd, rel=1e-5)
