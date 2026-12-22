"""Smoke / integration tests for the original (reference-book) wats_sewer model.

This is the base WATS process matrix (Hvitved-Jacobsen, Vollertsen & Nielsen
2013, Tables 9.1-9.4): aerobic/anoxic/anaerobic heterotrophic carbon turnover
plus the sulfur cycle (sulfate reduction + chemical/biological sulfide oxidation
to sulfate), with state-derived (charge-balance) pH. It carries no
nitrate-dosing, methane or elemental-sulfur extensions.
These tests check it compiles with the expected shape, solves pH from the state,
and is finite and differentiable end-to-end.
"""


import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.core.ph_solver import solve_ph


@pytest.fixture
def cond():
    return aquakin.SpatialConditions.uniform(1, T=20.0, A_V=56.7, X_BF=10.0)


def test_compiles_with_expected_shape(wats_sewer):
    assert wats_sewer.name == "wats_sewer"
    assert wats_sewer.n_reactions == 34
    assert wats_sewer.n_species == 15
    # State-derived pH (the WATS acid/base chemistry), not user-supplied.
    assert wats_sewer.derived_fields == ["pH"]
    assert "pH" not in wats_sewer.conditions_required
    assert set(wats_sewer.conditions_required) == {"T", "A_V", "X_BF"}


def test_is_base_wats_without_extensions(wats_sewer):
    """No nitrate-dosing / methane / elemental-sulfur extension species."""
    for absent in ("X_S0", "S_CH4", "X_BA"):
        assert absent not in wats_sewer.species_index


def test_biofilm_growth_is_half_order(wats_sewer, cond):
    """The biofilm heterotrophic growth follows the book's 1/2-order kinetics in
    the electron acceptor (WATS Eqs 5.3 aerobic, 5.30 anoxic): the aerobic biofilm
    growth rate scales as S_O^0.5, i.e. quadrupling DO doubles the rate."""
    p = wats_sewer.default_parameters()
    C0 = wats_sewer.default_concentrations()
    io = wats_sewer.species_index["S_O"]

    def rates(so):
        return np.asarray(wats_sewer.rates(C0.at[io].set(so), p, cond.fields, 0))

    r1, r4 = rates(1.0), rates(4.0)
    ratio = np.divide(r4, r1, out=np.zeros_like(r4), where=np.abs(r1) > 1e-9)
    half_order = np.sum((np.abs(ratio - 2.0) < 0.02) & (np.abs(r1) > 1e-6))
    # the two aerobic biofilm growth reactions + biofilm sulfide oxidation
    assert half_order >= 3


def test_rates_finite(wats_sewer, cond):
    r = wats_sewer.rates(wats_sewer.default_concentrations(), wats_sewer.default_parameters(), cond.fields, 0)
    assert r.shape == (34,)
    assert bool(jnp.all(jnp.isfinite(r)))


def test_ph_is_solved_from_state(wats_sewer, cond):
    """The derived pH is the charge-balance solve of the state's own totals
    (the ``speciation:`` block's species and molar masses), done by hand."""
    C0 = wats_sewer.default_concentrations()
    si = wats_sewer.species_index
    derived = wats_sewer.derived_condition_fn(C0, wats_sewer.default_parameters(), cond.fields, 0)
    expected = solve_ph(
        tot_carbonate=C0[si["S_CO2"]] / 12000.0,
        tot_acetate=C0[si["S_VFA"]] / 64000.0,
        tot_ammonia=C0[si["S_NH"]] / 14000.0,
        tot_phosphate=C0[si["S_PO4"]] / 31000.0,
        tot_sulfide=C0[si["sumS"]] / 32000.0,
        strong_anion_eq=2.0 * C0[si["S_SO4"]] / 32000.0 + C0[si["S_NO"]] / 14000.0,
        z_cation_eq=3.28e-3,
        T_kelvin=293.15,
    )
    assert float(derived["pH"]) == pytest.approx(float(expected), rel=1e-12)


def test_rhs_parameter_derivative_matches_fd(wats_sewer, cond):
    """The chemistry RHS's derivative w.r.t. the parameters (a JVP along one
    random direction, scaled by the parameters so every component moves)
    matches a central difference of it (step 1e-5, error ~1e-10 relative).
    A non-finite column would poison the JVP, so this also covers finiteness."""
    model, conds = wats_sewer, cond
    C0 = model.default_concentrations()
    p = model.default_parameters()

    def rhs(pp):
        return model.dCdt(C0, pp, conds.fields, 0, stoich=model.compute_stoich(pp))

    v = p * jnp.asarray(np.random.default_rng(0).uniform(0.5, 1.5, p.shape))
    _, jv = jax.jvp(rhs, (p,), (v,))
    h = 1e-5
    fd = (rhs(p + h * v) - rhs(p - h * v)) / (2.0 * h)
    scale = float(jnp.max(jnp.abs(jv)))
    assert scale > 0.0
    np.testing.assert_allclose(np.asarray(jv), np.asarray(fd), rtol=1e-7, atol=1e-8 * scale)


@pytest.mark.parametrize("reaction,substrate", [("aer_growth_SB_biofilm", "S_B"),
                                                ("aer_growth_VFA_biofilm", "S_VFA")])
def test_biofilm_aerobic_growth_balances_carbon_on_its_own_yield(wats_sewer, reaction, substrate):
    """The inorganic carbon a biofilm aerobic growth row releases is the carbon
    of the substrate it takes (1/y_hf of it) less the carbon it builds into
    biomass, so it follows the biofilm yield y_hf, not the bulk yield y_hw.
    Checked with y_hf moved away from y_hw (the defaults are equal)."""
    p = np.asarray(wats_sewer.default_parameters()).copy()
    pi = wats_sewer.param_index
    p[pi["y_hf"]] = 0.45
    S = np.asarray(wats_sewer.compute_stoich(jnp.asarray(p)))
    row = S[wats_sewer.reaction_names.index(reaction)]
    si = wats_sewer.species_index
    carbon_taken = -row[si[substrate]] * p[pi["i_cit_sb"]]
    expected = carbon_taken - p[pi["i_cit_bio"]] * row[si["X_BH"]]
    assert row[si[substrate]] == pytest.approx(-1 / 0.45, rel=1e-12)
    assert row[si["S_CO2"]] == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("substrate", [0.0, 1e-12, 2.0])
@pytest.mark.parametrize("path,so,sno", [("aer", 4.0, 0.0), ("anox", 0.0, 3.0)])
def test_endogenous_maintenance_runs_without_substrate(wats_sewer, cond, substrate, path, so, sno):
    """The endogenous-biomass maintenance demand is q_m * acceptor term * X_BH *
    0.1/(0.1 + S_B + S_VFA), shared between the S_B and VFA biomass rows. It
    does not switch off when S_B = S_VFA = 0 exactly: there it is the full
    q_m * acceptor term * X_BH (#1484)."""
    p = wats_sewer.default_parameters()
    pv = {n: float(p[i]) for n, i in wats_sewer.param_index.items()}
    si = wats_sewer.species_index
    C = np.asarray(wats_sewer.default_concentrations()).copy()
    C[si["S_B"]] = C[si["S_VFA"]] = substrate
    C[si["S_O"]], C[si["S_NO"]], C[si["X_BH"]] = so, sno, 30.0
    r = dict(zip(wats_sewer.reaction_names, np.asarray(wats_sewer.rates(jnp.asarray(C), p, cond.fields, 0)), strict=True))
    total = r[f"maint_{path}_SB_biomass"] + r[f"maint_{path}_VFA_biomass"]
    if path == "aer":
        acceptor = so / (pv["k_o"] + so)
    else:
        acceptor = pv["k_o"] / (pv["k_o"] + so) * sno / (pv["k_no"] + sno)
    expected = pv["q_m"] * acceptor * 30.0 * 0.1 / (0.1 + 2 * substrate)  # T = 20 C
    assert total == pytest.approx(expected, rel=1e-12)
    if substrate > 0:  # S_B and VFA equal: the demand splits evenly
        assert r[f"maint_{path}_SB_biomass"] == pytest.approx(total / 2, rel=1e-12)


def test_biofilm_growth_constant_is_the_published_typical_value(wats_sewer):
    """The half-order aerobic biofilm growth constant k_1/2 is the typical value
    Calabro et al. (2009) give, 4.0 g O2^0.5 m^-0.5 d^-1 (range 2.0-6.0; the WATS
    book calibrates 6 for one site), not the 18 the model carried (#1484)."""
    k = float(wats_sewer.default_parameters()[wats_sewer.param_index["k_12_o2"]])
    assert k == pytest.approx(4.0, rel=1e-12)


_BIOFILM_HYDROLYSIS = [
    f"{mode}_hydrolysis_{xs}_biofilm"
    for xs in ("XS1", "XS2")
    for mode in ("aer", "anox", "anae")
]


@pytest.mark.parametrize("reaction", _BIOFILM_HYDROLYSIS)
def test_biofilm_hydrolysis_uses_the_water_phase_temperature_coefficient(wats_sewer, reaction):
    """WATS applies alpha_w to hydrolysis in water and biofilm alike (Eqs 5.4,
    5.31, 6.21), so each biofilm hydrolysis rate at 10 degC is a_w**-10 times
    its rate at 20 degC, not a_f**-10."""
    p = wats_sewer.default_parameters()
    a_w = float(p[wats_sewer.param_index["a_w"]])
    C0 = wats_sewer.default_concentrations()
    C = C0.at[wats_sewer.species_index["S_O"]].set(1.0).at[wats_sewer.species_index["S_NO"]].set(2.0)
    i = wats_sewer.reaction_names.index(reaction)

    def rate(T):
        c = aquakin.SpatialConditions.uniform(1, T=T, A_V=56.7, X_BF=10.0)
        return float(wats_sewer.rates(C, p, c.fields, 0)[i])

    r20 = rate(20.0)
    assert r20 > 0.0
    np.testing.assert_allclose(rate(10.0) / r20, a_w**-10.0, rtol=1e-10)


def _rates_at(wats_sewer, cond, **state):
    si = wats_sewer.species_index
    C = np.asarray(wats_sewer.default_concentrations(), dtype=float).copy()
    for name, value in state.items():
        C[si[name]] = value
    r = wats_sewer.rates(jnp.asarray(C), wats_sewer.default_parameters(), cond.fields, 0)
    return dict(zip(wats_sewer.reaction_names, np.asarray(r).tolist(), strict=True))


def test_anoxic_growth_runs_at_jiang_s_reduction_factor(wats_sewer, cond):
    """Anoxic bulk growth on S_B is aerobic growth's rate times eta_NO = 0.51,
    Jiang et al. (2009) Table 2 (#1584), with the oxygen and nitrate switches
    taking the place of the oxygen Monod term."""
    p = wats_sewer.default_parameters()
    k_o, k_no = (float(p[wats_sewer.param_index[n]]) for n in ("k_o", "k_no"))
    so, sno = 0.02, 1.5
    r = _rates_at(wats_sewer, cond, S_O=so, S_NO=sno, S_B=40.0, X_BH=30.0)
    aer_switch = so / (k_o + so)
    anox_switch = sno / (k_no + sno) * k_o / (k_o + so)
    ratio = r["anox_growth_SB_bulk"] / r["aer_growth_SB_bulk"]
    assert ratio == pytest.approx(0.51 * anox_switch / aer_switch, rel=1e-12)


def test_fermentation_is_half_saturated_at_calabro_s_k_fe(wats_sewer, cond):
    """Bulk fermentation is half its S_B-saturated rate at S_B = K_fe = 20 g COD/m3,
    the default of Calabro et al. (2009) Table 1 (#1584)."""
    anaerobic = {"S_O": 0.0, "S_NO": 0.0, "X_BH": 30.0}
    at_k = _rates_at(wats_sewer, cond, S_B=20.0, **anaerobic)["fermentation_bulk"]
    plenty = 1.0e7
    saturated = _rates_at(wats_sewer, cond, S_B=plenty, **anaerobic)["fermentation_bulk"]
    assert at_k == pytest.approx(0.5 * saturated * (plenty + 20.0) / plenty, rel=1e-12)


#: Sulfide oxidized per O2 consumed (g S/g O2): chemical, Nielsen et al. (2004)
#: p. 192; biological, Nielsen et al. (2006) Table 5 and, in the biofilm,
#: Nielsen et al. (2005).
_RC = {
    "sulfide_chemoxidation_bulk": 0.8,
    "sulfide_biooxidation_bulk": 2.0,
    "sulfide_oxidation_biofilm": 2.0,
}


@pytest.mark.parametrize("reaction", sorted(_RC))
def test_sulfide_oxidation_takes_one_over_rc_of_oxygen(wats_sewer, reaction):
    """Each sulfide oxidation consumes 1/RC g O2 per g S (book Table 9.4, #1584),
    not the 2 g O2/g S of complete oxidation to sulfate, and moves the sulfur to
    S_SO4 unchanged."""
    S = np.asarray(wats_sewer.compute_stoich(wats_sewer.default_parameters()))
    row = S[wats_sewer.reaction_names.index(reaction)]
    si = wats_sewer.species_index
    assert row[si["S_O"]] == pytest.approx(-1.0 / _RC[reaction], rel=1e-12)
    assert row[si["sumS"]] == -1.0
    assert row[si["S_SO4"]] == 1.0


def test_only_the_sulfide_oxidations_acknowledge_a_cod_imbalance_of_the_kept_sulfur(wats_sewer):
    """The three oxidations book their partly oxidized sulfur as sulfate (COD 0)
    while consuming 1/RC g O2, so each loses exactly 2 - 1/RC g COD per g S, and
    nothing else in the model is acknowledged: the entries cannot hide another
    imbalance."""
    from aquakin.utils.balance import conservation_findings

    findings, held, stale = conservation_findings(wats_sewer, wats_sewer.composition())
    assert findings == [] and stale == []
    assert {(a.reaction, a.quantity) for a in held} == {(r, "COD") for r in _RC}
    for a in held:
        assert a.residual == pytest.approx(1.0 / _RC[a.reaction] - 2.0, rel=1e-12)
