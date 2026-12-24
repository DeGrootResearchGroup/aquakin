"""The nitrite level of the plant-wide model (``plantwide_nitrite``), generated
by ``examples/plantwide/models/_make_plantwide_nitrite.py``.

Checked against independent references:

- conservation: COD, N, C and P close in every reaction, and the units check
  is clean;
- without nitrite the level is the bio-P level: every inherited process runs
  at the same rate, each nitrate-reducing process now as its first step (to
  nitrite) at Hiatt & Grady's (2008) share of it, while its second step
  (nitrite to N2) is idle;
- the anammox stoichiometry is Strous et al.'s (1998): 1.32 mol nitrite
  consumed and 0.26 mol nitrate made per mol ammonium, 1.02 mol N2;
- the AOB and NOB growth rates, evaluated by hand from their sources (Monod
  on ammonium and nitrite, free ammonia and free nitrous acid inhibition after
  Hiatt & Grady 2008, oxygen affinities of Daebel et al. 2007), and the
  anammox growth rate of Hao et al. (2002) at 30 C and 20 C;
- the gradient of a nitrifier batch matches a central difference.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from tests.plantwide_states import conditions, state_vector

MODELS = Path(__file__).parents[2] / "examples" / "plantwide" / "models"
T20, PH = 293.15, 7.0


@pytest.fixture(scope="module")
def nitrite():
    return aquakin.load_model_from_file(MODELS / "plantwide_nitrite.yaml")


@pytest.fixture(scope="module")
def bio_p():
    return aquakin.load_model_from_file(MODELS / "plantwide_bio_p.yaml")


_vector = state_vector


def _conditions():
    return conditions(T20, PH)


def test_every_reaction_conserves_cod_n_c_and_p_and_units_are_clean(nitrite):
    assert nitrite.check_conservation() == []
    assert nitrite.check_units() == []
    assert {"SNO2", "XAOB", "XNOB", "XAMX"} <= set(nitrite.species)
    assert "XAUT" not in nitrite.species


def test_without_nitrite_every_process_runs_as_in_the_bio_p_level(nitrite, bio_p):
    """A mixed liquor with heterotrophs, PAOs and GAOs (with their storage),
    nitrate and a little oxygen, no nitrite and no nitrifiers: each process the
    two levels share runs at the same rate, each nitrate-reducing process of the
    bio-P level runs here as its first step at 0.28 / 0.8 of the rate (Hiatt &
    Grady's nitrate step against ASM2d's anoxic factor), except the PAOs'
    maintenance, which keeps the full rate (a demand, not a denitrification
    capacity), and its second step does not run. The tolerance is the switches' nitrite term at zero."""
    state = dict(
        SO2=0.05, SF=20.0, SA=10.0, SPRO=5.0, SNH4=15.0, SNO3=5.0, SPO4=10.0, SIC=60.0,
        SI=30.0, XI=500.0, XS=200.0, XH=1500.0,
        XPAO=600.0, XPP=150.0, XGLY_PAO=120.0, XPHA_PAO_AC=40.0, XPHA_PAO_PR=10.0,
        XGAOC=300.0, XGLY_GAOC=80.0, XPHA_GAOC_AC=30.0, XPHA_GAOC_PR=5.0,
        XGAOA=200.0, XGLY_GAOA=50.0, XPHA_GAOA_AC=10.0, XPHA_GAOA_PR=15.0,
    )  # fmt: skip
    r_n = dict(zip(nitrite.reaction_names, np.asarray(
        nitrite.rates(_vector(nitrite, state), nitrite.default_parameters(), _conditions(), 0)), strict=True))
    r_b = dict(zip(bio_p.reaction_names, np.asarray(
        bio_p.rates(_vector(bio_p, state), bio_p.default_parameters(), _conditions(), 0)), strict=True))  # fmt: skip
    split = [name for name in r_b if f"{name}_NO3_NO2" in r_n]
    assert len(split) == 11  # 3 heterotroph and 8 PAO anoxic processes (GAOs have none)
    for name, rate in r_b.items():
        if name in split:
            share = 1.0 if "maintenance" in name else 0.28 / 0.8
            assert r_n[f"{name}_NO3_NO2"] == pytest.approx(share * rate, rel=1e-10, abs=1e-12), name
            assert r_n[f"{name}_NO2_N2"] == 0.0, name
        elif name in r_n:
            assert r_n[name] == pytest.approx(rate, rel=1e-10, abs=1e-12), name
    assert any(r > 0.0 for name, r in r_b.items() if name in split)


def test_anammox_stoichiometry_is_strous(nitrite):
    """Strous et al. (1998): NH4 : NO2 : NO3 : N2 = 1 : 1.32 : 0.26 : 1.02 (mol).
    The model gives the nitrite and nitrate coefficients; the ammonium and N2
    follow from the COD and N balances, so the ratios check those balances
    against the published ones (N2 to Strous's two figures)."""
    S = np.asarray(nitrite.compute_stoich(nitrite.default_parameters()))
    row = S[nitrite.reaction_names.index("growth_of_anammox")]
    col = nitrite.species_index
    nh4 = -row[col["SNH4"]]
    assert -row[col["SNO2"]] / nh4 == pytest.approx(1.32, rel=1e-9)
    assert row[col["SNO3"]] / nh4 == pytest.approx(0.26, rel=1e-9)
    assert row[col["SN2"]] / 2.0 / nh4 == pytest.approx(1.02, abs=0.005)


def _rates_at(model, state, T, pH):
    conditions = {"T": jnp.asarray([T]), "pH": jnp.asarray([pH])}
    rates = model.rates(_vector(model, state), model.default_parameters(), conditions, 0)
    return dict(zip(model.reaction_names, np.asarray(rates), strict=True))


@pytest.mark.parametrize(("T", "pH"), [(293.15, 7.0), (288.15, 7.8)])
def test_nitrifier_growth_is_monod_on_ammonium_and_nitrite_inhibited_by_fa_and_fna(nitrite, T, pH):
    """AOB and NOB growth written out by hand: AOB 0.9 1/d (Jones et al. 2005),
    NOB 0.78 1/d (Hiatt & Grady 2008), with the growth thetas the generator
    fits to Kaelin et al.'s (2009) net growth (1.103899434 and 1.075318211:
    regression values here; the fit itself is checked against Kaelin by
    ``test_net_growth_follows_kaelin_and_aob_overtake_nob_when_warm``);
    Monod on total ammonium (0.6, Mannucci et al. 2020) and total nitrite
    (0.1); apparent floc oxygen half-saturations 0.65 and 0.23 (Daebel et al.
    2007); free ammonia and free nitrous acid from Hiatt & Grady's eqs 2-5. AOB
    are inhibited by free nitrous acid only (0.2, Hellinga et al. 1998), NOB by
    free ammonia (0.2) and free nitrous acid (0.04, Hiatt & Grady). The
    nutrient terms are the core's. All in closed form, hence rel=1e-10."""
    state = dict(SO2=1.5, SNH4=30.0, SNO2=8.0, SPO4=5.0, XAOB=100.0, XNOB=50.0)
    rates = _rates_at(nitrite, state, T, pH)
    p = {k: float(nitrite.default_parameters()[i]) for k, i in nitrite.param_index.items()}
    fa = 30.0 * 10**pH / (np.exp(6344.0 / T) + 10**pH)
    fna = 8.0 / (np.exp(-2300.0 / T) * 10**pH)
    mu_aob = 0.9 * 1.103899434 ** (T - 293.15)
    mu_nob = 0.78 * 1.075318211 ** (T - 293.15)
    p_aob, p_nob = 5.0 / (p["KP_AOB"] + 5.0), 5.0 / (p["KP_NOB"] + 5.0)
    aob = (
        mu_aob * 30.0 / (0.6 + 30.0) * 1.5 / (0.65 + 1.5) * 0.2 / (0.2 + fna)
        * p_aob * 100.0
    )  # fmt: skip
    nob = (
        mu_nob * 8.0 / (0.1 + 8.0) * 1.5 / (0.23 + 1.5) * 0.04 / (0.04 + fna) * 0.2 / (0.2 + fa)
        * 30.0 / (p["KNH4_H"] + 30.0) * p_nob * 50.0
    )  # fmt: skip
    assert rates["growth_of_AOB"] == pytest.approx(aob, rel=1e-10)
    assert rates["growth_of_NOB"] == pytest.approx(nob, rel=1e-10)


def _anoxic_maintenance(model, no3, no2):
    """PAO anoxic maintenance by acceptor: (on nitrate, on nitrite), g COD/m3/d,
    without oxygen; the bio-P level's single process counts as on nitrate."""
    state = dict(SNO3=no3, SNO2=no2, SNH4=10.0, SPO4=5.0, SIC=60.0,
                 XPAO=500.0, XPP=100.0, XGLY_PAO=60.0, XPHA_PAO_AC=60.0, XPHA_PAO_PR=20.0)  # fmt: skip
    rates = {n: r for n, r in _rates_at(model, state, T20, PH).items() if "anoxic_maintenance" in n}
    on_no2 = sum(r for n, r in rates.items() if n.endswith("_NO2_N2"))
    return sum(rates.values()) - on_no2, on_no2


@pytest.mark.parametrize(("no3", "no2"), [(10.0, 0.0), (0.0, 10.0), (8.0, 2.0), (0.1, 0.3)])
def test_anoxic_maintenance_runs_at_its_full_rate_shared_by_acceptor(nitrite, bio_p, no3, no2):
    """Maintenance is a demand, not a denitrification capacity: with nitrate and
    nitrite together at N it is the bio-P level's rate at N of nitrate (Meijer
    2004, Table 7b row 16, has no reduction factor), shared between the two in
    proportion to their concentrations."""
    full, _ = _anoxic_maintenance(bio_p, no3 + no2, 0.0)
    on_no3, on_no2 = _anoxic_maintenance(nitrite, no3, no2)
    assert full > 0.0
    assert on_no3 == pytest.approx(full * no3 / (no3 + no2), rel=1e-12)
    assert on_no2 == pytest.approx(full * no2 / (no3 + no2), rel=1e-12)


def test_anoxic_maintenance_is_safe_without_nitrate_or_nitrite(nitrite):
    """With neither acceptor it is zero and its gradient finite; just above zero
    its derivative in each is the closed form ``full / KNO3_PAO`` (``full`` the
    rate at saturating nitrate). At exactly zero the clip on negative states
    halves it, as for every rate."""
    assert _anoxic_maintenance(nitrite, 0.0, 0.0) == (0.0, 0.0)
    saturated, _ = _anoxic_maintenance(nitrite, 1e12, 0.0)
    k = float(nitrite.default_parameters()[nitrite.param_index["KNO3_PAO"]])
    state = dict(SNH4=10.0, SPO4=5.0, SIC=60.0, XPAO=500.0, XPP=100.0,
                 XGLY_PAO=60.0, XPHA_PAO_AC=60.0, XPHA_PAO_PR=20.0)  # fmt: skip
    jacobian = jax.jacfwd(lambda y: nitrite.rates(y, nitrite.default_parameters(), _conditions(), 0))
    assert bool(jnp.all(jnp.isfinite(jacobian(_vector(nitrite, state)))))
    J = jacobian(_vector(nitrite, {**state, "SNO3": 1e-12, "SNO2": 1e-12}))
    for step, species in (("_NO3_NO2", "SNO3"), ("_NO2_N2", "SNO2")):
        rows = [i for i, n in enumerate(nitrite.reaction_names) if "anoxic_maintenance" in n and n.endswith(step)]
        slope = float(sum(J[i, nitrite.species_index[species]] for i in rows))
        assert slope == pytest.approx(saturated / k, rel=1e-9)


AUTOTROPH_GROWTH = {"KP_AOB": "growth_of_AOB", "KP_NOB": "growth_of_NOB", "KP_AMX": "growth_of_anammox"}

# Every growing group present, phosphate at the affinities' own scale, and a
# little oxygen so aerobic, anoxic and anaerobic processes all run.
_LOW_P = dict(
    SO2=0.05, SF=20.0, SA=10.0, SPRO=5.0, SH2=0.01, SNH4=15.0, SNO3=2.0, SNO2=1.0, SIC=60.0,
    XS=200.0, XH=1500.0, XAOB=100.0, XNOB=50.0, XAMX=20.0, XPRO=10.0, XAC=10.0, XH2M=10.0,
    XPAO=600.0, XPP=150.0, XGLY_PAO=60.0, XPHA_PAO_AC=40.0, XPHA_PAO_PR=10.0,
)  # fmt: skip


def _low_p_rates(model, spo4=0.01, T=T20, **changed):
    """Every rate at ``_LOW_P`` with phosphate ``spo4`` and the parameters ``changed``."""
    p = model.default_parameters()
    for name, value in changed.items():
        p = p.at[model.param_index[name]].set(value)
    rates = model.rates(_vector(model, {**_LOW_P, "SPO4": spo4}), p, conditions(T, PH), 0)
    return dict(zip(model.reaction_names, np.asarray(rates), strict=True))


@pytest.mark.parametrize("name", AUTOTROPH_GROWTH)
def test_an_autotroph_phosphate_affinity_acts_on_its_own_group_alone(nitrite, name):
    """At 0.01 g P/m3, a group's affinity lowered from 0.01 to 0.001 (Meijer et
    al. 2001's change for the nitrifiers) raises its growth by the ratio of the
    two Monod terms, (0.01 / 0.011) / (0.01 / 0.02), and moves no other rate."""
    base, lowered = _low_p_rates(nitrite), _low_p_rates(nitrite, **{name: 0.001})
    reaction = AUTOTROPH_GROWTH[name]
    assert base[reaction] > 0.0
    assert lowered.pop(reaction) / base.pop(reaction) == pytest.approx(0.02 / 0.011, rel=1e-12)
    assert lowered == base


def test_the_heterotroph_phosphate_affinity_leaves_the_autotrophs_alone(nitrite):
    """``KP_H`` moves heterotroph growth and no AOB, NOB or anammox rate."""
    base, lowered = _low_p_rates(nitrite), _low_p_rates(nitrite, KP_H=0.001)
    for reaction in AUTOTROPH_GROWTH.values():
        assert lowered[reaction] == base[reaction]
    assert lowered["aerobic_growth_on_SF"] > 1.5 * base["aerobic_growth_on_SF"]


def test_default_autotroph_affinities_reproduce_the_shared_one_exactly(nitrite, tmp_path):
    """At the defaults every rate is bit-identical to the model whose autotrophs
    take the heterotrophs' ``KP_H``, below, at and above the affinity, at 10
    and 20 C."""
    text = (MODELS / "plantwide_nitrite.yaml").read_text()
    head, reactions = text.split("\nreactions:\n")
    for name in AUTOTROPH_GROWTH:
        assert len(re.findall(rf"\b{name}\b", reactions)) == 1
        reactions = re.sub(rf"\b{name}\b", "KP_H", reactions)
    for level in ("plantwide_core.yaml", "plantwide_bio_p.yaml"):
        shutil.copy(MODELS / level, tmp_path)
    path = tmp_path / "plantwide_nitrite.yaml"
    path.write_text(f"{head}\nreactions:\n{reactions}")
    shared = aquakin.load_model_from_file(path)
    for spo4 in (0.0, 0.001, 0.01, 0.5):
        for T in (283.15, 293.15):
            assert _low_p_rates(nitrite, spo4, T) == _low_p_rates(shared, spo4, T), (spo4, T)


def test_heterotroph_nitrite_reduction_half_saturates_at_latimer_value(nitrite):
    """Nitrite to N2 by heterotrophs runs at half its nitrite-saturated rate
    at 0.05 g N/m3 (Latimer et al. 2009), whatever the other factors: the
    ratio of the rate at 0.05 to that at 1000 is 0.5 * 1000.05 / 1000."""
    base = dict(SO2=0.0, SA=20.0, SNH4=10.0, SPO4=5.0, SIC=60.0, XH=1000.0)
    name = "anoxic_growth_on_SA_NO2_N2"
    low = _rates_at(nitrite, {**base, "SNO2": 0.05}, 293.15, 7.0)[name]
    high = _rates_at(nitrite, {**base, "SNO2": 1000.0}, 293.15, 7.0)[name]
    assert low > 0.0
    assert low / high == pytest.approx(0.5 * 1000.05 / 1000.0, rel=1e-10)


@pytest.mark.parametrize("T", [293.15, 283.15])
def test_nitrifier_decay_is_the_werf_measurement(nitrite, T):
    """Aerobic decay: AOB 0.17 1/d with theta 1.029 (WERF, Jones et al. 2005;
    Friedrich et al. 2017), NOB 0.089 1/d with theta 1.036 (Friedrich et al.).
    At 10 C, 0.128 and 0.062, Friedrich et al.'s tabulated values (to their
    three figures). Without oxygen, nitrate or nitrite it runs at 0.15 of the
    aerobic rate (Siegrist et al. 1999, Table 1: 0.12 to 0.16)."""
    state = dict(SO2=8.0, SNH4=10.0, SPO4=5.0, XAOB=100.0, XNOB=50.0)
    rates = _rates_at(nitrite, state, T, 7.0)
    p = {k: float(nitrite.default_parameters()[i]) for k, i in nitrite.param_index.items()}
    aerobic = 8.0 / (p["KO2_H"] + 8.0)
    switch = aerobic + p["eta_b_NOX_AUT"] * 0.0 + 0.15 * (1.0 - aerobic)
    assert rates["decay_of_XAOB"] == pytest.approx(0.17 * 1.029 ** (T - 293.15) * switch * 100.0, rel=1e-10)
    assert rates["decay_of_XNOB"] == pytest.approx(0.089 * 1.036 ** (T - 293.15) * switch * 50.0, rel=1e-10)
    if T == 283.15:
        assert rates["decay_of_XAOB"] / (switch * 100.0) == pytest.approx(0.128, abs=5e-4)
        assert rates["decay_of_XNOB"] / (switch * 50.0) == pytest.approx(0.062, abs=5e-4)


def test_anammox_growth_is_hao_at_30_and_20_c(nitrite):
    """Hao et al. (2002): 0.072 1/d at 30 C (their Table AIII; Strous et al.
    1998 report 0.065 at 32-33 C), with
    oxygen inhibition 0.01 and affinities 0.07 (ammonium) and 0.05 (nitrite);
    at 20 C the activation energy of 70 kJ/mol gives 0.028 1/d (Hao et al.
    quote 0.03). theta is rounded to 10 figures, hence rel=1e-8."""
    state = dict(SO2=0.02, SNH4=0.1, SNO2=0.2, SPO4=5.0, XAMX=100.0)
    p = {k: float(nitrite.default_parameters()[i]) for k, i in nitrite.param_index.items()}
    terms = 0.1 / (0.07 + 0.1) * 0.2 / (0.05 + 0.2) * 0.01 / (0.01 + 0.02) * 5.0 / (p["KP_AMX"] + 5.0) * 100.0
    arrhenius = np.exp(-70000.0 / 8.314 * (1.0 / 293.15 - 1.0 / 303.15))
    assert 0.072 * arrhenius == pytest.approx(0.028, abs=5e-4)
    assert _rates_at(nitrite, state, 303.15, 7.0)["growth_of_anammox"] == pytest.approx(0.072 * terms, rel=1e-8)
    assert _rates_at(nitrite, state, 293.15, 7.0)["growth_of_anammox"] == pytest.approx(
        0.072 * arrhenius * terms, rel=1e-8
    )


def test_anammox_decay_without_acceptors_has_its_own_factor(nitrite):
    """0.25 of the aerobic rate, our choice (no source measured it), which the
    nitrifiers' and heterotrophs' factors do not move."""
    state = dict(SNH4=10.0, SPO4=5.0, XAMX=100.0)
    p = nitrite.default_parameters()
    i = nitrite.reaction_names.index("decay_of_XAMX")

    def rate(q):
        return float(nitrite.rates(_vector(nitrite, state), q, conditions(303.15, PH), 0)[i])

    assert rate(p) == pytest.approx(0.25 * 0.003 * 100.0, rel=1e-12)
    for other in ("eta_b_AN", "eta_b_AN_AUT"):
        assert rate(p.at[nitrite.param_index[other]].set(1.0)) == rate(p)
    assert rate(p.at[nitrite.param_index["eta_b_AN_AMX"]].set(1.0)) == pytest.approx(4.0 * rate(p), rel=1e-12)


def _net_max_growth(nitrite, T):
    """Maximum net growth (growth minus aerobic decay, 1/d) of AOB and NOB at
    ``T``: every substrate saturating and the FA / FNA inhibition removed."""
    p = nitrite.default_parameters()
    for name in ("KI_FNA_AOB", "KI_FA_NOB", "KI_FNA_NOB"):
        p = p.at[nitrite.param_index[name]].set(1e12)
    big = 1e9
    state = dict(SO2=big, SNH4=big, SNO2=big, SPO4=big, XAOB=1.0, XNOB=1.0)
    conditions = {"T": jnp.asarray([T]), "pH": jnp.asarray([7.0])}
    r = dict(zip(nitrite.reaction_names, np.asarray(nitrite.rates(_vector(nitrite, state), p, conditions, 0)), strict=True))
    return r["growth_of_AOB"] - r["decay_of_XAOB"], r["growth_of_NOB"] - r["decay_of_XNOB"]


def test_net_growth_follows_kaelin_and_aob_overtake_nob_when_warm(nitrite):
    """Net growth relative to 20 C follows Kaelin et al.'s (2009) measured
    exp(0.120 (T - 20)) for AOB and exp(0.078 (T - 20)) for NOB over 10-25 C,
    to the fit's error (growth theta fitted with decay on its own theta: 6% for
    AOB, 1% for NOB). NOB outgrow AOB at 16 C, inside the 5-20 C range where
    Hellinga et al. (1998) report nitrite oxidizers growing faster, and AOB
    outgrow NOB at 25 and 35 C, as in the SHARON process."""
    aob20, nob20 = _net_max_growth(nitrite, 293.15)
    for t_c in (10.0, 15.0, 25.0):
        aob, nob = _net_max_growth(nitrite, 273.15 + t_c)
        assert aob / aob20 == pytest.approx(np.exp(0.120 * (t_c - 20.0)), rel=0.06), t_c
        assert nob / nob20 == pytest.approx(np.exp(0.078 * (t_c - 20.0)), rel=0.01), t_c
    aob16, nob16 = _net_max_growth(nitrite, 289.15)
    assert nob16 > aob16
    for t_c in (25.0, 35.0):
        aob, nob = _net_max_growth(nitrite, 273.15 + t_c)
        assert aob > nob, t_c


def _nitrifier_batch(nitrite):
    """An aerated AOB and NOB batch, without heterotrophs or anammox."""
    p = nitrite.default_parameters().at[nitrite.param_index["muAMX"]].set(0.0)
    c = _vector(nitrite, dict(SO2=8.0, SNH4=40.0, SNO3=1.0, SIC=500.0, SPO4=50.0, XAOB=30.0, XNOB=20.0))
    reactor = aquakin.BatchReactor(
        nitrite,
        aquakin.SpatialConditions.uniform(T=T20, pH=PH),
        settings=aquakin.SolverSettings(rtol=1e-10, atol=1e-10),
    )
    return reactor, c, p


@pytest.mark.slow
def test_gradient_of_batch_nitrite_matches_a_central_difference(nitrite):
    """d(nitrite after 0.1 d)/d(muAOB) by reverse mode against a central
    difference with a relative step of 1e-4.

    About 37 s, nearly all compiling the reverse-mode solve of this
    111-reaction model, so it runs in the slow tier; the fast tier checks a
    reverse-mode gradient through the same solve path on the bio-P level
    (``test_plantwide_bio_p.py``)."""
    r_n, c_n, p_n = _nitrifier_batch(nitrite)
    k = nitrite.param_index["muAOB"]

    def nitrite_at(params):
        return r_n.solve(c_n, t_span=(0.0, 0.1), params=params).C_named("SNO2")[-1]

    grad = jax.grad(nitrite_at)(p_n)[k]
    h = 1e-4 * p_n[k]
    fd = (nitrite_at(p_n.at[k].add(h)) - nitrite_at(p_n.at[k].add(-h))) / (2 * h)
    assert jax.config.x64_enabled
    assert float(grad) > 0.0
    assert float(grad) == pytest.approx(float(fd), rel=1e-5)
