"""COD / nitrogen conservation tests for the ASM1<->ADM1 interfaces."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import ADM1DigesterUnit, CSTRUnit, Plant
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.interfaces import ADM1toASM1, ASM1toADM1
from aquakin.plant.translators import IdentityTranslator, apply_translator
from tests.helpers import model_parameters
from tests.validation import bsm2_digester_reference as bsm2


@pytest.fixture
def nets():
    return aquakin.load_model("asm1"), aquakin.load_model("adm1")


def _asm_vec(asm1, **over):
    C = jnp.zeros((asm1.n_species,))
    for sp, v in over.items():
        C = C.at[asm1.species_index[sp]].set(float(v))
    return C


_CODEQUIV = 40.0 / 14.0


def _contents(asm1, adm1, asm_params=None, adm_params=None):
    """Nitrogen contents (gN/gCOD) of the pools the interfaces map, from the two
    models' parameter vectors (``None``: defaults). ADM1 declares its contents in
    kmolN/kgCOD, 14 times smaller than gN/gCOD; ASM1 declares gN/gCOD."""
    pa = asm1.default_parameters() if asm_params is None else asm_params
    pd = adm1.default_parameters() if adm_params is None else adm_params
    a = lambda name: float(pa[asm1.param_index[name]])
    d = lambda name: 14.0 * float(pd[adm1.param_index[name]])
    return {"aa": d("N_aa"), "xc": d("N_xc"), "adm_bac": d("N_bac"), "adm_inert": d("N_I"),
            "asm_bac": a("i_XB"), "asm_inert": a("i_XP")}


def _asm_cod(asm1, C):
    return float(sum(C[asm1.species_index[s]]
                     for s in ("SI", "SS", "XI", "XS", "XB_H", "XB_A", "XP")))


def _asm_n(asm1, C, n):
    g = lambda s: float(C[asm1.species_index[s]])
    return (g("SNH") + g("SND") + g("XND")
            + n["asm_bac"] * (g("XB_H") + g("XB_A"))
            + n["asm_inert"] * (g("XI") + g("XP")))


def _adm_cod(adm1, y):
    return float(sum(y[adm1.species_index[s]] for s in
                     ("S_su", "S_aa", "S_fa", "S_va", "S_bu", "S_pro", "S_ac",
                      "S_I", "X_c", "X_ch", "X_pr", "X_li", "X_I"))) * 1000.0


def _adm_n(adm1, y, n):
    gi = adm1.species_index
    S_IN = float(y[gi["S_IN"]]) * 14000.0
    n_aa = n["aa"] * float(y[gi["S_aa"]] + y[gi["X_pr"]]) * 1000.0
    n_in = n["adm_inert"] * float(y[gi["S_I"]] + y[gi["X_I"]]) * 1000.0
    n_xc = n["xc"] * float(y[gi["X_c"]]) * 1000.0
    return S_IN + n_aa + n_in + n_xc


def _assert_grad_matches_fd(f, C, h=1e-4):
    """``jax.grad(f)`` at ``C`` matches a central finite difference of ``f``.

    The check is along one random direction scaled by ``C`` itself, so species
    at zero stay at zero (the interfaces clip at zero, where a difference would
    straddle the kink). The step ``1e-4`` (relative, since the direction is
    scaled by ``C``) leaves truncation and round-off near 1e-12 on these smooth
    algebraic maps. A map that divides by its input (the interfaces divide by
    their nitrogen contents) has a relative truncation error of about ``h**2``,
    so a derivative with respect to a nitrogen content takes ``h = 1e-5``.
    """
    v = C * jnp.asarray(np.random.default_rng(0).uniform(0.5, 1.5, C.shape))
    g = jax.grad(f)(C)
    fd = (float(f(C + h * v)) - float(f(C - h * v))) / (2.0 * h)
    assert float(g @ v) == pytest.approx(fd, rel=1e-8)


def test_cod_conserved_anaerobic_feed(nets):
    """For an anaerobic feed (SO = SNO = 0) all COD is conserved across the
    interface (no electron-acceptor demand)."""
    asm1, adm1 = nets
    trans = ASM1toADM1(source_model=asm1, target_model=adm1)
    C = _asm_vec(asm1, SI=28.0, SS=3.0, XI=95.0, XS=360.0, XB_H=50.0, XB_A=0.1,
                 XP=0.7, SNH=35.0, SND=5.0, XND=16.0, SALK=7.0, SO=0.0, SNO=0.0)
    y = trans.translate(C)
    assert _adm_cod(adm1, y) == pytest.approx(_asm_cod(asm1, C), rel=1e-6)


def test_nitrogen_conserved(nets):
    asm1, adm1 = nets
    trans = ASM1toADM1(source_model=asm1, target_model=adm1)
    C = _asm_vec(asm1, SI=28.0, SS=3.0, XI=95.0, XS=360.0, XB_H=50.0, XB_A=0.1,
                 XP=0.7, SNH=35.0, SND=5.0, XND=16.0, SALK=7.0, SO=0.0, SNO=0.0)
    y = trans.translate(C)
    n = _contents(asm1, adm1)
    assert _adm_n(adm1, y, n) == pytest.approx(_asm_n(asm1, C, n), rel=1e-6)


def test_electron_acceptor_demand_removes_cod(nets):
    """With O2/NO3 present, exactly the electron-acceptor COD demand is removed."""
    asm1, adm1 = nets
    trans = ASM1toADM1(source_model=asm1, target_model=adm1)
    C = _asm_vec(asm1, SI=28.0, SS=40.0, XI=95.0, XS=360.0, XB_H=200.0, XB_A=10.0,
                 XP=0.7, SNH=35.0, SND=5.0, XND=16.0, SALK=7.0, SO=5.0, SNO=8.0)
    demand = 5.0 + _CODEQUIV * 8.0
    y = trans.translate(C)
    assert _adm_cod(adm1, y) == pytest.approx(_asm_cod(asm1, C) - demand, rel=1e-6)
    # Nitrogen is still conserved (biomass-N freed by the demand goes to S_IN).
    n = _contents(asm1, adm1)
    assert _adm_n(adm1, y, n) == pytest.approx(_asm_n(asm1, C, n), rel=1e-6)


def test_outputs_nonnegative_and_finite(nets):
    asm1, adm1 = nets
    trans = ASM1toADM1(source_model=asm1, target_model=adm1)
    C = _asm_vec(asm1, SI=28.0, SS=3.0, XI=95.0, XS=360.0, XB_H=50.0, XB_A=0.1,
                 XP=0.7, SNH=35.0, SND=5.0, XND=16.0, SALK=7.0)
    y = trans.translate(C)
    assert jnp.all(jnp.isfinite(y))
    # COD/IN/inert states must be non-negative.
    for sp in ("S_su", "S_aa", "S_I", "X_ch", "X_pr", "X_li", "X_I", "S_IN", "S_IC"):
        assert float(y[adm1.species_index[sp]]) >= -1e-12


def test_grad_through_interface(nets):
    asm1, adm1 = nets
    trans = ASM1toADM1(source_model=asm1, target_model=adm1)
    C = _asm_vec(asm1, SS=40.0, XS=360.0, XB_H=200.0, SNH=35.0, SND=5.0, XND=16.0,
                 SALK=7.0)
    _assert_grad_matches_fd(lambda c: jnp.sum(trans.translate(c)), C)


def test_excess_acceptor_demand_over_conserves_cod_by_default(nets):
    """When the electron-acceptor (O2+NO3) COD demand exceeds the degradable COD,
    each cascade draw clamps at zero, so only the available COD is removed and the
    surplus demand is silently dropped -- COD is over-conserved (the documented
    pathological regime). The default interface does NOT raise."""
    asm1, adm1 = nets
    trans = ASM1toADM1(source_model=asm1, target_model=adm1)
    # demand = CODequiv*SNO = 285.7 gCOD, far above the 35 gCOD of degradable pools.
    C = _asm_vec(asm1, SI=28.0, XI=95.0, XP=0.7, SS=10.0, XS=20.0, XB_H=5.0,
                 SNH=35.0, SND=5.0, XND=16.0, SALK=7.0, SNO=100.0)
    demand = _CODEQUIV * 100.0
    degradable = 10.0 + 20.0 + 5.0                  # SS + XS + XB_H (XB_A = 0)
    y = trans.translate(C)
    # Only the available COD is removed -- not the full (larger) demand...
    assert _adm_cod(adm1, y) == pytest.approx(_asm_cod(asm1, C) - degradable, rel=1e-6)
    # ...so COD is over-conserved by exactly the dropped surplus demand.
    surplus = demand - degradable
    assert surplus > 0
    assert (_adm_cod(adm1, y) - (_asm_cod(asm1, C) - demand)
            == pytest.approx(surplus, rel=1e-6))


def test_strict_raises_on_excess_acceptor_demand(nets):
    """``ASM1toADM1(strict=True)`` raises when the electron-acceptor demand is not
    fully absorbed by the degradable COD, instead of silently over-conserving. A
    normal anoxic feed (demand <= degradable COD) still passes."""
    asm1, adm1 = nets
    strict = ASM1toADM1(source_model=asm1, target_model=adm1, strict=True)
    # In-regime anoxic feed: the demand is absorbed, so strict does not fire.
    C_ok = _asm_vec(asm1, SI=28.0, SS=40.0, XI=95.0, XS=360.0, XB_H=200.0, XB_A=10.0,
                    SNH=35.0, SND=5.0, XND=16.0, SALK=7.0, SO=5.0, SNO=8.0)
    assert jnp.all(jnp.isfinite(strict.translate(C_ok)))
    # Nitrate far exceeding the degradable COD: the surplus is dropped -> raise.
    C_bad = _asm_vec(asm1, SI=28.0, XI=95.0, XP=0.7, SS=10.0, XS=20.0, XB_H=5.0,
                     SNH=35.0, SND=5.0, XND=16.0, SALK=7.0, SNO=100.0)
    with pytest.raises(RuntimeError, match="over-conserved"):
        strict.translate(C_bad)


def test_strict_accepts_a_demand_the_last_pool_just_covers(nets):
    """505 g COD/m3 of nitrate and oxygen demand against 510 degradable: the
    autotrophs, the last pool drawn on, cover the end of it, so nothing is
    dropped and the result is the ordinary one."""
    asm1, adm1 = nets
    C = _asm_vec(asm1, SS=60.0, XS=380.0, XB_H=50.0, XB_A=20.0, SNH=35.0, SND=4.0, XND=16.0,
                 SALK=7.0, SNO=175.0, SO=5.0)
    models = dict(source_model=asm1, target_model=adm1)
    strict = ASM1toADM1(**models, strict=True).translate(C)
    np.testing.assert_array_equal(strict, ASM1toADM1(**models).translate(C))
    assert _adm_cod(adm1, strict) == pytest.approx(5.0, rel=1e-9)


# --- the partition itself, not only its totals ------------------------------
#
# Conservation holds whatever pool the COD goes to, so these compare every
# output: with the streams of the BSM2 model on both sides of the digester (the
# sources are in tests/validation/bsm2_digester_reference.py), and with the
# interface written as plain if/else steps (the rules of Nopens et al. 2009, as
# the module's own documentation states them).


def test_asm2adm_reproduces_the_bsm2_digester_feed(nets):
    """BSM2's ASM1 stream into the interface gives the published ADM1 stream
    out of it, to the published digits. ``S_IC`` sets the pH used, so it alone
    is not a check."""
    asm1, adm1 = nets
    params = model_parameters(asm1, {"i_XB": bsm2.ASM1_BIOMASS_N})
    out = ASM1toADM1(source_model=asm1, target_model=adm1).translate_with_parameters(
        _asm_vec(asm1, **bsm2.INFLUENT_ASM1), params, None, digester_pH=bsm2.DIGESTER_PH
    )
    for name in ASM1toADM1.TARGET_SPECIES:
        got, published = float(out[adm1.species_index[name]]), bsm2.INFLUENT.get(name, 0.0)
        assert got == pytest.approx(published, rel=3e-5, abs=0), name


def test_adm2asm_reproduces_the_bsm2_digester_effluent(nets):
    """The published ADM1 effluent, to its five digits, gives BSM2's ASM1 one."""
    asm1, adm1 = nets
    out = ADM1toASM1(source_model=adm1, target_model=asm1).translate(
        jnp.asarray(bsm2.state_vector(adm1, bsm2.REFERENCE_SS)), digester_pH=bsm2.DIGESTER_PH
    )
    for name, expected in bsm2.EFFLUENT_ASM1.items():
        assert float(out[asm1.species_index[name]]) == pytest.approx(expected, rel=3e-5, abs=0), name


def _take(want, *pools):
    """Draw ``want`` from each pool in turn: what each gives, and what is still wanted."""
    given = []
    for pool in pools:
        given.append(min(want, pool))
        want -= given[-1]
    return given, want


def _asm2adm_by_steps(c, *, aa, inert, biomass, pH, T=308.15, si_n=0.0):
    """The ASM1 -> ADM1 interface in g COD and g N, one plain step at a time.
    ``aa``, ``inert`` and ``biomass`` are g N/g COD; ``si_n`` that of ASM1's SI."""
    given, _ = _take(c["SO"] + 40.0 / 14.0 * c["SNO"], c["SS"], c["XS"], c["XB_H"], c["XB_A"])
    SS, XS = c["SS"] - given[0], c["XS"] - given[1]
    XB = c["XB_H"] + c["XB_A"] - given[2] - given[3]
    SNH, SND, XND = c["SNH"] + biomass * (given[2] + given[3]), c["SND"], c["XND"]
    # Soluble substrate becomes amino acids while soluble organic N lasts, then sugar.
    amino = min(SS, SND / aa)
    sugar, SND = SS - amino, SND - aa * amino
    # Slowly degradable substrate becomes protein while XND lasts, then 70 % lipid.
    protein = min(XS, XND / aa)
    XND -= aa * protein
    lipid, carbohydrate = 0.7 * (XS - protein), 0.3 * (XS - protein)
    # 32 % of the biomass is inert; the rest is protein as far as N goes, then 40 % lipid.
    N = biomass * XB - inert * 0.32 * XB
    if aa * 0.68 * XB < N:
        more, XND = 0.68 * XB, XND + N - aa * 0.68 * XB
    else:
        (extra,), _ = _take(aa * 0.68 * XB - N, XND)
        more, XND = (N + extra) / aa, XND - extra
    protein += more
    lipid += 0.4 * (0.68 * XB - more)
    carbohydrate += 0.6 * (0.68 * XB - more)
    # Soluble inerts need N: their own, then SND, XND and ammonia; the rest is sugar.
    own = c["SI"] * si_n / inert
    given, short = _take(inert * (c["SI"] - own), SND, XND, SNH)
    S_IN = (SND + XND + SNH - sum(given)) / 14000.0
    # Charges at the digester pH, the pKa moved from 25 C by van't Hoff.
    move = lambda pK, dH: pK - dH / (8.3145 * math.log(10.0)) * (1.0 / 298.15 - 1.0 / T)
    ammonium = 1.0 / (1.0 + 10.0 ** (pH - move(9.25, 51965.0)))
    bicarbonate = 1.0 / (1.0 + 10.0 ** (move(6.35, 7646.0) - pH))
    water_side = (c["SNH"] - c["SNO"]) / 14000.0 - c["SALK"] / 1000.0
    strong = water_side + 10.0 ** (pH - move(14.0, 55900.0)) - 10.0**-pH
    kg = {
        "S_su": sugar + short / inert, "S_aa": amino, "S_I": own + sum(given) / inert,
        "X_ch": carbohydrate, "X_pr": protein, "X_li": lipid, "X_I": 0.32 * XB + c["XI"] + c["XP"],
    }
    return {
        **{name: g / 1000.0 for name, g in kg.items()},
        "S_IN": S_IN, "S_IC": (ammonium * S_IN - water_side) / bicarbonate,
        "S_cat": max(strong, 0.0), "S_an": max(-strong, 0.0),
    }


_FEED = dict(SI=30.0, SS=60.0, XI=95.0, XS=360.0, XB_H=50.0, XB_A=20.0, XP=7.0,
             SNH=35.0, SND=4.0, XND=16.0, SALK=7.0)
# Each feed takes a branch of the partition the others do not.
_FEEDS = {
    "nitrogen short": ({}, {}),
    "nitrate takes SS and part of XS": ({"SNO": 40.0, "SO": 3.0}, {}),
    "nitrate reaches the heterotrophs": ({"SNO": 160.0, "SO": 5.0}, {}),
    "nitrate reaches the autotrophs": ({"SNO": 168.0, "SO": 5.0}, {}),
    "nitrate outruns every pool": ({"SNO": 250.0}, {}),
    "organic nitrogen to spare": ({"SND": 9.0, "XND": 60.0}, {}),
    "biomass richer than protein": ({"XND": 36.0}, {"i_XB": 0.15}),
    # Below about 0.0858 g N/g COD the biomass is short of N for its protein.
    "biomass draws all the XND left": ({"XND": 37.0, "XB_H": 400.0}, {"i_XB": 0.08}),
    "biomass draws part of the XND left": ({"XND": 45.0, "XB_H": 400.0}, {"i_XB": 0.08}),
    "inerts exhaust the SND": ({"SI": 60.0, "SND": 7.0, "XND": 45.0}, {}),
    "inerts exhaust the ammonia": ({"SI": 300.0, "SNH": 5.0}, {}),
    "more ammonia than alkalinity": ({"SNH": 90.0, "SALK": 1.0}, {}),
}


@pytest.mark.parametrize("feed", _FEEDS)
def test_asm2adm_is_its_steps_on_every_branch(nets, feed):
    asm1, adm1 = nets
    changes, contents = _FEEDS[feed]
    params = model_parameters(asm1, contents)
    n = _contents(asm1, adm1, asm_params=params)
    c = {**dict.fromkeys(asm1.species, 0.0), **_FEED, **changes}
    out = ASM1toADM1(source_model=asm1, target_model=adm1).translate_with_parameters(
        _asm_vec(asm1, **c), params, None, digester_pH=7.3
    )
    expected = _asm2adm_by_steps(
        c, aa=n["aa"], inert=n["adm_inert"], biomass=n["asm_bac"], pH=7.3
    )
    for name in ASM1toADM1.TARGET_SPECIES:
        # The largest output is about 0.4; 1e-13 is its round-off.
        assert float(out[adm1.species_index[name]]) == pytest.approx(
            expected.get(name, 0.0), rel=1e-6, abs=1e-13
        ), name


def test_asm2adm_reads_its_own_settings(nets):
    """Another digester temperature and a nitrogen content of the soluble inerts."""
    asm1, adm1 = nets
    n = _contents(asm1, adm1)
    c = {**dict.fromkeys(asm1.species, 0.0), **_FEED}
    interface = ASM1toADM1(source_model=asm1, target_model=adm1, T_op=328.15, pH_adm=7.6, fsni=0.02)
    out = interface.translate(_asm_vec(asm1, **c))
    expected = _asm2adm_by_steps(
        c, aa=n["aa"], inert=n["adm_inert"], biomass=n["asm_bac"], pH=7.6, T=328.15, si_n=0.02
    )
    for name, value in expected.items():
        assert float(out[adm1.species_index[name]]) == pytest.approx(value, rel=1e-6, abs=1e-13), name


# --- ADM1 -> ASM1 (adm2asm) -------------------------------------------------

def _adm_cod_full(adm1, C):
    """Total ADM1 COD including the soluble gases S_h2 / S_ch4."""
    return float(sum(C[adm1.species_index[s]] for s in (
        "S_su", "S_aa", "S_fa", "S_va", "S_bu", "S_pro", "S_ac", "S_h2",
        "S_ch4", "S_I", "X_c", "X_ch", "X_pr", "X_li", "X_su", "X_aa", "X_fa",
        "X_c4", "X_pro", "X_ac", "X_h2", "X_I"))) * 1000.0


def _adm_n_full(adm1, C, n):
    gi = adm1.species_index
    g = lambda s: float(C[gi[s]])
    biomass = 1000.0 * (g("X_su") + g("X_aa") + g("X_fa") + g("X_c4")
                        + g("X_pro") + g("X_ac") + g("X_h2"))
    return (g("S_IN") * 14000.0 + n["adm_bac"] * biomass
            + n["aa"] * (g("S_aa") + g("X_pr")) * 1000.0
            + n["adm_inert"] * (g("S_I") + g("X_I")) * 1000.0
            + n["xc"] * g("X_c") * 1000.0)


def _asm_n_out(asm1, y, n):
    g = lambda s: float(y[asm1.species_index[s]])
    return g("SNH") + g("SND") + g("XND") + n["asm_inert"] * (g("XI") + g("XP"))


def test_adm2asm_nitrogen_conserved(nets):
    asm1, adm1 = nets
    trans = ADM1toASM1(source_model=adm1, target_model=asm1)
    C = adm1.default_concentrations()  # realistic digester steady state
    y = trans.translate(C)
    n = _contents(asm1, adm1)
    assert _asm_n_out(asm1, y, n) == pytest.approx(_adm_n_full(adm1, C, n), rel=1e-6)


def test_adm2asm_cod_conserved_minus_stripped_gas(nets):
    """COD is conserved except for S_h2 + S_ch4, which strip to gas."""
    asm1, adm1 = nets
    trans = ADM1toASM1(source_model=adm1, target_model=asm1)
    C = adm1.default_concentrations()
    stripped = float(C[adm1.species_index["S_h2"]]
                     + C[adm1.species_index["S_ch4"]]) * 1000.0
    y = trans.translate(C)
    asm_cod = float(sum(y[asm1.species_index[s]]
                        for s in ("SI", "SS", "XI", "XS", "XB_H", "XB_A", "XP")))
    assert asm_cod == pytest.approx(_adm_cod_full(adm1, C) - stripped, rel=1e-6)


def test_the_alkalinity_of_an_acid_digester_is_its_charge_balance(nets):
    """At pH 5.2 the volatile acids are part dissociated, so their pKa values
    count. The alkalinity (mol/m3) is the negative charge the effluent's acids
    and bicarbonate carry, plus the ammonia's when it is all returned as
    ammonium, by Henderson-Hasselbalch; the soluble inerts keep 0.02 g N/g COD."""
    asm1, adm1 = nets
    T, pH, si_n = 328.15, 5.2, 0.02
    c = {"S_va": 1.3, "S_bu": 2.1, "S_pro": 3.2, "S_ac": 4.4, "S_IC": 0.06, "S_IN": 0.05, "S_I": 3.0}
    move = lambda pK, dH: pK - dH / (8.3145 * math.log(10.0)) * (1.0 / 298.15 - 1.0 / T)
    base = lambda pK: 1.0 / (1.0 + 10.0 ** (pK - pH))  # the dissociated share
    # g COD per mol of each acid, and its pKa at 25 C, which the interface keeps.
    acids = {"S_va": (208.0, 4.86), "S_bu": (160.0, 4.82), "S_pro": (112.0, 4.88), "S_ac": (64.0, 4.76)}
    anions = sum(c[name] / cod * base(pK) for name, (cod, pK) in acids.items())
    anions += c["S_IC"] * base(move(6.35, 7646.0))
    n = _contents(asm1, adm1)
    SNH = c["S_IN"] * 14000.0 + (n["adm_inert"] - si_n) * c["S_I"] * 1000.0  # g N/m3
    ammonium = c["S_IN"] * (1.0 - base(move(9.25, 51965.0)))
    interface = ADM1toASM1(source_model=adm1, target_model=asm1, T_op=T, pH_adm=pH, fsni=si_n)
    out = interface.translate(adm1.concentrations(c, base="zero"))
    get = lambda name: float(out[asm1.species_index[name]])
    assert get("SNH") == pytest.approx(SNH, rel=1e-12)
    assert get("SALK") == pytest.approx(1000.0 * (anions - ammonium + SNH / 14000.0), rel=1e-6)
    assert get("SS") == pytest.approx(11000.0, rel=1e-12)


def test_adm2asm_outputs_finite_and_grad(nets):
    asm1, adm1 = nets
    trans = ADM1toASM1(source_model=adm1, target_model=asm1)
    C = adm1.default_concentrations()
    y = trans.translate(C)
    assert jnp.all(jnp.isfinite(y))
    # No nitrate/oxygen/biomass produced by the digester effluent.
    for sp in ("SO", "SNO", "XB_H", "XB_A"):
        assert float(y[asm1.species_index[sp]]) == pytest.approx(0.0, abs=1e-12)
    _assert_grad_matches_fd(lambda c: jnp.sum(trans.translate(c)), C)


# --- digester-pH feedback ---------------------------------------------------

def test_asm2adm_uses_digester_pH(nets):
    """asm2adm evaluates its inorganic-carbon charge balance at the supplied
    digester pH; the fixed pH_adm is only the standalone fallback."""
    asm1, adm1 = nets
    trans = ASM1toADM1(source_model=asm1, target_model=adm1)  # pH_adm = 7.0
    C = _asm_vec(asm1, SI=28.0, SS=3.0, XI=95.0, XS=360.0, XB_H=50.0, XB_A=0.1,
                 XP=0.7, SNH=35.0, SND=5.0, XND=16.0, SALK=7.0, SO=0.0, SNO=0.0)
    sic = adm1.species_index["S_IC"]
    # No pH supplied == evaluating at the fixed pH_adm.
    assert float(trans.translate(C)[sic]) == pytest.approx(
        float(trans.translate(C, digester_pH=7.0)[sic]), rel=1e-12)
    # A higher digester pH shifts S_IC (more bicarbonate -> lower total IC).
    sic_70 = float(trans.translate(C, digester_pH=7.0)[sic])
    sic_73 = float(trans.translate(C, digester_pH=7.3)[sic])
    assert sic_73 < sic_70
    assert abs(sic_73 - sic_70) / sic_70 > 0.02
    # COD and N are pH-independent, so still conserved at the shifted pH.
    y = trans.translate(C, digester_pH=7.3)
    assert _adm_cod(adm1, y) == pytest.approx(_asm_cod(asm1, C), rel=1e-6)
    n = _contents(asm1, adm1)
    assert _adm_n(adm1, y, n) == pytest.approx(_asm_n(asm1, C, n), rel=1e-6)


def test_adm2asm_uses_digester_pH(nets):
    """adm2asm evaluates its alkalinity charge balance at the supplied digester
    pH; conservation is unaffected and the gradient matches a finite difference."""
    asm1, adm1 = nets
    trans = ADM1toASM1(source_model=adm1, target_model=asm1)
    C = adm1.default_concentrations()
    salk = asm1.species_index["SALK"]
    assert float(trans.translate(C)[salk]) == pytest.approx(
        float(trans.translate(C, digester_pH=7.0)[salk]), rel=1e-12)
    assert float(trans.translate(C, digester_pH=7.3)[salk]) != pytest.approx(
        float(trans.translate(C, digester_pH=7.0)[salk]), rel=1e-6)
    y = trans.translate(C, digester_pH=7.3)
    n = _contents(asm1, adm1)
    assert _asm_n_out(asm1, y, n) == pytest.approx(_adm_n_full(adm1, C, n), rel=1e-6)
    _assert_grad_matches_fd(lambda c: jnp.sum(trans.translate(c, digester_pH=7.3)), C)


@pytest.mark.slow
def test_plant_feeds_digester_pH_to_interface():
    """In the assembled BSM2 plant the ASM->ADM interface is fed the digester's
    state-derived pH, so the digester inlet the plant resolves uses that pH
    (~7.3), not the interface's fixed pH_adm of 7.0."""
    from aquakin.plant.bsm import bsm2_warm_start
    from aquakin.plant.bsm.bsm2 import (
        BSM2_CONSTANT_INFLUENT_T,
        bsm2_asm1_model,
        bsm2_asm1_parameter_vector,
        bsm2_constant_influent,
        bsm2_parameters,
        build_bsm2,
    )

    asm1 = bsm2_asm1_model()
    adm1 = aquakin.load_model("adm1")
    plant = build_bsm2(asm1_model=asm1, adm1_model=adm1)
    plant.add_influent("feed",
                       bsm2_constant_influent(asm1, T=BSM2_CONSTANT_INFLUENT_T))
    params = bsm2_parameters(asm1, adm1)
    y0 = bsm2_warm_start(plant)
    plant.derivative(y0, params=params)   # build the state / parameter layouts
    states = plant.states_by_unit(y0)
    di = adm1.species_index

    dig_pH = float(plant.units["digester"].operating_pH(
        states["digester"], plant._params_for_unit("digester", params)))
    assert 7.0 < dig_pH < 7.6     # the digester operates near pH 7.3, not 7.0

    # The digester inlet the plant actually resolves.
    all_outputs, streams = plant._resolve_streams(0.0, states, params)
    inlet = plant._collect_inputs("digester", all_outputs, streams, states, params)
    inlet_C = inlet[plant.units["digester"].input_ports[0]].C
    sludge = all_outputs[("sludge_mix", "out")]
    iface = ASM1toADM1(source_model=asm1, target_model=adm1)
    # The plant gives the interface the run's parameters (BSM2's i_XB, say), so
    # the references translate with the same ones.
    run = (bsm2_asm1_parameter_vector(asm1), adm1.default_parameters())
    sic_plant = float(inlet_C[di["S_IC"]])
    sic_fb = float(iface.translate_with_parameters(sludge.C, *run, digester_pH=dig_pH)[di["S_IC"]])
    sic_fixed = float(iface.translate_with_parameters(sludge.C, *run)[di["S_IC"]])
    # The plant feeds the digester pH (matches the fed-back translation) and so
    # differs materially from the fixed-pH_adm result.
    assert sic_plant == pytest.approx(sic_fb, rel=1e-9)
    assert abs(sic_plant - sic_fixed) / sic_fixed > 0.03


def test_needs_src_ph_influent_edge_warns():
    """Defensive: a ``needs_src_pH`` translator wired to an EXTERNAL influent has
    no source unit (so no state-derived pH), and the pH feedback would silently
    fall back to the fixed ``pH_adm``. The connection-index build warns rather
    than failing silently. Not reachable in shipped plants (the digester is
    always a real source unit), so this exercises the defensive guard directly."""
    from aquakin.plant.plant import Connection, Plant

    class _SrcPHTranslator:
        needs_src_pH = True

        def translate(self, C, digester_pH=None):
            return C

    plant = Plant("defensive", time_unit="d")
    plant._unit_order = ["sink"]
    plant.connections = [
        Connection(from_unit=None, from_port="feed", to_unit="sink",
                   to_port="in", translator=_SrcPHTranslator()),
    ]
    with pytest.warns(UserWarning, match="needs_src_pH"):
        plant._build_connection_index()


# --- nitrogen contents read from the models' parameters ---------------------

# The pools whose nitrogen contents the interfaces read, each moved from its
# default. The ASM1 and ADM1 inert contents move together, so the inerts that
# pass between the models with their COD unchanged keep their nitrogen.
_MOVED = {"asm": {"i_XB": 0.9, "i_XP": 1.1},
          "adm": {"N_aa": 1.3, "N_bac": 1.2, "N_xc": 0.8, "N_I": 1.1}}


def _moved_parameters(asm1, adm1):
    pa, pd = asm1.default_parameters(), adm1.default_parameters()
    for name, factor in _MOVED["asm"].items():
        pa = pa.at[asm1.param_index[name]].multiply(factor)
    for name, factor in _MOVED["adm"].items():
        pd = pd.at[adm1.param_index[name]].multiply(factor)
    return pa, pd


def _anaerobic_feed(asm1, **over):
    return _asm_vec(asm1, **{**dict(SI=28.0, SS=3.0, XI=95.0, XS=360.0, XB_H=50.0,
                                    XB_A=0.1, XP=0.7, SNH=35.0, SND=5.0, XND=16.0,
                                    SALK=7.0), **over})


@pytest.mark.parametrize("over", [{}, {"SS": 40.0, "XB_H": 200.0, "XB_A": 10.0,
                                       "SO": 5.0, "SNO": 8.0}],
                         ids=["anaerobic", "acceptor_demand"])
def test_asm2adm_conserves_nitrogen_with_the_contents_of_the_run(nets, over):
    """With every nitrogen content moved from its default, asm2adm reads the
    contents from the parameter vectors it is given and conserves nitrogen
    counted with those same contents (the biomass that meets the acceptor
    demand releases its nitrogen at the moved ``i_XB``)."""
    asm1, adm1 = nets
    trans = ASM1toADM1(source_model=asm1, target_model=adm1)
    pa, pd = _moved_parameters(asm1, adm1)
    n = _contents(asm1, adm1, pa, pd)
    C = _anaerobic_feed(asm1, **over)
    y = trans.translate_with_parameters(C, pa, pd)
    assert _adm_n(adm1, y, n) == pytest.approx(_asm_n(asm1, C, n), rel=1e-6)
    # The default contents would not balance it: the moved ones are what is read.
    assert _adm_n(adm1, y, n) != pytest.approx(_asm_n(asm1, C, _contents(asm1, adm1)),
                                               rel=1e-3)


def test_adm2asm_conserves_nitrogen_with_the_contents_of_the_run(nets):
    """With every nitrogen content moved from its default, adm2asm reads the
    contents from the parameter vectors it is given and conserves nitrogen
    counted with those same contents."""
    asm1, adm1 = nets
    trans = ADM1toASM1(source_model=adm1, target_model=asm1)
    pa, pd = _moved_parameters(asm1, adm1)
    n = _contents(asm1, adm1, pa, pd)
    C = adm1.default_concentrations()
    y = trans.translate_with_parameters(C, pd, pa)
    assert _asm_n_out(asm1, y, n) == pytest.approx(_adm_n_full(adm1, C, n), rel=1e-6)


def test_translate_uses_the_models_default_contents(nets):
    """``translate`` is ``translate_with_parameters`` at the models' defaults."""
    asm1, adm1 = nets
    pa, pd = asm1.default_parameters(), adm1.default_parameters()
    a2d = ASM1toADM1(source_model=asm1, target_model=adm1)
    d2a = ADM1toASM1(source_model=adm1, target_model=asm1)
    C_asm, C_adm = _anaerobic_feed(asm1), adm1.default_concentrations()
    np.testing.assert_array_equal(a2d.translate(C_asm),
                                  a2d.translate_with_parameters(C_asm, pa, pd))
    np.testing.assert_array_equal(d2a.translate(C_adm),
                                  d2a.translate_with_parameters(C_adm, pd, pa))


@pytest.mark.parametrize("side", ["source", "target"])
def test_grad_through_interfaces_wrt_nitrogen_contents(nets, side):
    """The derivative of each interface with respect to either model's
    parameter vector matches a central finite difference, and is not zero: a
    sensitivity to a nitrogen content reaches the mapping."""
    asm1, adm1 = nets
    a2d = ASM1toADM1(source_model=asm1, target_model=adm1)
    d2a = ADM1toASM1(source_model=adm1, target_model=asm1)
    pa, pd = asm1.default_parameters(), adm1.default_parameters()
    C_asm, C_adm = _anaerobic_feed(asm1), adm1.default_concentrations()
    rng = np.random.default_rng(1)
    w_adm = jnp.asarray(rng.uniform(0.5, 1.5, adm1.n_species))
    w_asm = jnp.asarray(rng.uniform(0.5, 1.5, asm1.n_species))
    if side == "source":
        f_a2d = lambda p: w_adm @ a2d.translate_with_parameters(C_asm, p, pd)
        f_d2a = lambda p: w_asm @ d2a.translate_with_parameters(C_adm, p, pa)
        p_a2d, p_d2a = pa, pd
    else:
        f_a2d = lambda p: w_adm @ a2d.translate_with_parameters(C_asm, pa, p)
        f_d2a = lambda p: w_asm @ d2a.translate_with_parameters(C_adm, pd, p)
        p_a2d, p_d2a = pd, pa
    for f, p in ((f_a2d, p_a2d), (f_d2a, p_d2a)):
        assert float(jnp.linalg.norm(jax.grad(f)(p))) > 0.0
        _assert_grad_matches_fd(f, p, h=1e-5)


def test_interface_refuses_a_model_without_its_nitrogen_contents(nets):
    """An interface reads named nitrogen-content parameters; a model that lacks
    one is refused when the interface is built, naming the parameter."""
    asm1, _adm1 = nets
    with pytest.raises(ValueError, match="no parameter 'N_aa'"):
        ASM1toADM1(source_model=asm1, target_model=asm1)


def test_apply_translator_gives_each_model_its_block_of_the_run(nets):
    """``apply_translator`` hands a parameterized translator its two models'
    blocks of the run's parameter vector, the defaults when there is no run,
    and passes any other translator through unchanged."""
    asm1, adm1 = nets
    a2d = ASM1toADM1(source_model=asm1, target_model=adm1)
    pa, pd = _moved_parameters(asm1, adm1)
    params_full = jnp.concatenate([pa, pd])
    blocks = {"asm1": (0, pa.size), "adm1": (pa.size, pd.size)}
    C = _anaerobic_feed(asm1)
    np.testing.assert_array_equal(apply_translator(a2d, C, 7.1, params_full, blocks),
                                  a2d.translate_with_parameters(C, pa, pd, digester_pH=7.1))
    np.testing.assert_array_equal(apply_translator(a2d, C, 7.1),
                                  a2d.translate(C, digester_pH=7.1))
    identity = IdentityTranslator(asm1)
    np.testing.assert_array_equal(apply_translator(identity, C, None, params_full, blocks), C)


def _with_parameter_unit(model, name, unit):
    import dataclasses

    return dataclasses.replace(model, parameter_units={**model.parameter_units, name: unit})


def test_interface_reads_a_nitrogen_content_in_the_unit_its_model_declares(nets):
    """A content declared on another scale of the same measure is converted: an
    ``i_XB`` of 80 g N/kg COD maps exactly as 0.08 g N/g COD does."""
    asm1, adm1 = nets
    asm1_kg = _with_parameter_unit(asm1, "i_XB", "g_N/kg_COD")
    pa = asm1.default_parameters().at[asm1.param_index["i_XB"]].set(0.08)
    pa_kg = pa.at[asm1.param_index["i_XB"]].set(80.0)
    C = _anaerobic_feed(asm1)
    np.testing.assert_allclose(
        ASM1toADM1(asm1_kg, adm1).translate_with_parameters(C, pa_kg, None),
        ASM1toADM1(asm1, adm1).translate_with_parameters(C, pa, None), rtol=1e-14)


def test_interface_refuses_or_warns_on_a_nitrogen_content_unit_it_cannot_use(nets):
    """A content declared in a unit of another quantity is refused when the
    interface is built; one whose unit cannot be read is taken to be the
    interface's unit, with a warning."""
    asm1, adm1 = nets
    with pytest.raises(ValueError, match="parameter 'N_aa' in 'g_N/m3', which cannot be converted"):
        ADM1toASM1(_with_parameter_unit(adm1, "N_aa", "g_N/m3"), asm1)
    with pytest.warns(UserWarning, match="cannot read the units 'furlongs'.*parameter 'N_I'"):
        trans = ADM1toASM1(_with_parameter_unit(adm1, "N_I", "furlongs"), asm1)
    C = adm1.default_concentrations()
    np.testing.assert_array_equal(trans.translate(C), ADM1toASM1(adm1, asm1).translate(C))


def test_coupling_pattern_covers_the_branches_the_nitrogen_contents_select(nets):
    """With ASM1's biomass nitrogen content at or below ADM1's (BSM2's 0.08 against
    the ASM1 default 0.086), biomass also feeds carbohydrates and lipids. The
    coloured solver's translator pattern must contain those couplings, though the
    models' default parameters never select that branch."""
    from aquakin.plant.translators import translator_coupling_pattern

    asm1, adm1 = nets
    P = translator_coupling_pattern(ASM1toADM1(asm1, adm1))
    pa = asm1.default_parameters().at[asm1.param_index["i_XB"]].set(0.08)
    J = jax.jacfwd(
        lambda x: ASM1toADM1(asm1, adm1).translate_with_parameters(x, pa, None, digester_pH=7.0)
    )(_anaerobic_feed(asm1))
    live = np.abs(np.asarray(J)) > 0.0
    assert live[adm1.species_index["X_ch"], asm1.species_index["XB_H"]]
    assert not (live & ~P).any()


def test_a_strict_translators_guard_is_not_tripped_by_its_pattern(nets):
    """The pattern was found by trying random mixtures, some of which break the
    limit that ``strict=True`` guards, so no plant with it could be solved (#2154)."""
    from aquakin.plant.translators import translator_coupling_pattern

    strict = translator_coupling_pattern(ASM1toADM1(*nets, strict=True))
    np.testing.assert_array_equal(strict, translator_coupling_pattern(ASM1toADM1(*nets)))


@pytest.mark.parametrize("make", [lambda a, d: ASM1toADM1(a, d), lambda a, d: ADM1toASM1(d, a)])
def test_a_translators_pattern_is_that_of_its_derivatives(nets, make):
    """The entries of the Jacobian over random mixtures, contents and pH are those
    of the traced pattern: none missed, none added."""
    from aquakin.plant.translators import translator_coupling_pattern

    translator = make(*nets)
    P = translator_coupling_pattern(translator)
    source, target = translator.source_model, translator.target_model
    C, ps, pt = (
        np.maximum(np.abs(np.asarray(v)), 1e-3)
        for v in (source.default_concentrations(), source.default_parameters(), target.default_parameters())
    )
    jacobian = jax.jit(
        jax.jacfwd(lambda x, pH, ps, pt: translator.translate_with_parameters(x, ps, pt, digester_pH=pH))
    )
    rng = np.random.default_rng(0)
    seen = np.zeros_like(P)
    for _ in range(200):
        x, a, b = (v * 10.0 ** rng.uniform(-w, w, v.size) for v, w in ((C, 2.0), (ps, 0.5), (pt, 0.5)))
        seen |= np.abs(np.asarray(jacobian(x, rng.uniform(6.0, 8.0), a, b))) > 0.0
    np.testing.assert_array_equal(seen, P)


class _PlainNumberPH:
    """A user's translator that reads the pH as a plain number and does not ask the
    plant for one, so it is given ``None``: by keyword, since it has no default."""

    def __init__(self, model):
        self.source_model = self.target_model = model

    def translate(self, C_source, digester_pH):
        pH = 7.0 if digester_pH is None else float(digester_pH)
        return C_source.at[0].add(10.0**-pH * C_source[1] if pH < 7.5 else 0.0)


def test_a_translator_that_asks_for_no_ph_is_given_none(simple_model):
    from aquakin.plant.translators import translator_coupling_pattern

    expected = np.eye(simple_model.n_species, dtype=bool)
    expected[0, 1] = True
    np.testing.assert_array_equal(translator_coupling_pattern(_PlainNumberPH(simple_model)), expected)


class _Spill:
    """A user's translator with a branch no ordinary mixture reaches: above 1e8,
    what is left of A goes to B."""

    def __init__(self, model):
        self.source_model = self.target_model = model

    def translate(self, C_source, digester_pH=None):
        over = jnp.maximum(C_source[0] - 1e8, 0.0)
        return C_source.at[0].add(-over).at[1].add(over)


def test_a_branch_that_trying_mixtures_would_miss_is_in_the_pattern(simple_model):
    from aquakin.plant.translators import translator_coupling_pattern

    expected = np.eye(simple_model.n_species, dtype=bool)
    expected[1, 0] = True
    np.testing.assert_array_equal(translator_coupling_pattern(_Spill(simple_model)), expected)


@pytest.mark.slow
def test_a_plant_with_a_strict_translator_solves_until_the_limit_is_broken(nets):
    asm1, adm1 = nets
    feed = {"SI": 30.0, "SS": 69.5, "XI": 2000.0, "XS": 8000.0, "XB_H": 3000.0, "SNH": 31.0, "SALK": 7.0}

    def end(strict, nitrate):
        plant = Plant("sludge", time_unit="d")
        for name in ("t0", "t1"):
            plant.add_unit(CSTRUnit(name, asm1, volume=100.0, input_port_names=["in"], conditions={"T": 293.15}))
        plant.add_unit(ADM1DigesterUnit("dig", adm1, volume=3400.0))
        plant.add_influent("feed", InfluentSeries.constant(asm1, {**feed, "SNO": nitrate}, Q=150.0), to="t0.in")
        plant.connect("t0", "t1")
        plant.connect("t1", "dig", translator=ASM1toADM1(asm1, adm1, strict=strict))
        assert plant.colored_jacobian_decision()[0] == "colored"
        return np.asarray(plant.solve((0.0, 2.0)).state[-1])

    np.testing.assert_array_equal(end(True, 5.0), end(False, 5.0))
    with pytest.raises(RuntimeError, match="electron-acceptor"):
        end(True, 1e5)


UNUSED_PKAS = [
    ("asm1_to_adm1", "pK_a_va_base", 4.86),
    ("asm1_to_adm1", "pK_a_bu_base", 4.82),
    ("asm1_to_adm1", "pK_a_pro_base", 4.88),
    ("asm1_to_adm1", "pK_a_ac_base", 4.76),
    ("adm1_to_asm1", "pK_w_base", 14.0),
]


@pytest.mark.parametrize(("kind", "setting", "default"), UNUSED_PKAS)
def test_a_pka_an_interface_does_not_use_is_refused_unless_it_is_the_default(
    asm1, adm1, kind, setting, default
):
    """Each interface has one or more pKa settings its charge balance does not
    read. Another value than the default would change nothing, so it is refused;
    the default, which saved projects hold, is taken."""
    make = {
        "asm1_to_adm1": lambda **kw: ASM1toADM1(source_model=asm1, target_model=adm1, **kw),
        "adm1_to_asm1": lambda **kw: ADM1toASM1(source_model=adm1, target_model=asm1, **kw),
    }[kind]
    assert getattr(make(**{setting: default}), setting) == default
    with pytest.raises(ValueError, match=f"{setting} has no effect.*restore the default, {default}"):
        make(**{setting: default + 0.1})


def test_the_pkas_an_interface_uses_can_still_be_set(asm1, adm1):
    """The settings the charge balances do read are not refused, and count: a
    higher pKa of ammonium leaves more of it charged at pH 7.5."""
    C_adm = adm1.default_concentrations()
    C_asm = asm1.concentrations({"SNH": 30.0, "SALK": 7.0, "XS": 5000.0, "XND": 200.0})
    for make, C, reads in (
        (lambda **kw: ASM1toADM1(source_model=asm1, target_model=adm1, **kw), C_asm,
         ("pK_w_base", "pK_a_co2_base", "pK_a_IN_base")),
        (lambda **kw: ADM1toASM1(source_model=adm1, target_model=asm1, **kw), C_adm,
         ("pK_a_va_base", "pK_a_bu_base", "pK_a_pro_base", "pK_a_ac_base", "pK_a_co2_base", "pK_a_IN_base")),
    ):  # fmt: skip
        base = np.asarray(make().translate(C, digester_pH=7.5))
        for name in reads:
            changed = make(**{name: getattr(make(), name) + 0.5}).translate(C, digester_pH=7.5)
            assert not np.array_equal(np.asarray(changed), base), name
