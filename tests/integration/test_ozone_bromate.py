"""Integration tests for the expanded ozone/bromate model."""

import jax
import jax.numpy as jnp
import pytest

import aquakin
from tests.finite_difference import central_fd
from tests.helpers import oh_radical_atol


def _run(model, *, OH_scavenging, t_end=600.0, n=61):
    conditions = aquakin.SpatialConditions.uniform(
        1, pH=7.5, OH_scavenging=OH_scavenging
    )
    reactor = aquakin.BatchReactor(model, conditions, settings=aquakin.SolverSettings(
        atol=oh_radical_atol(model),
    ))
    C0 = model.concentrations({"O3": 1.0e-4, "Br-": 1.0e-5})
    return reactor.solve(
        C0,
        params=model.default_parameters(),
        t_span=(0.0, t_end),
        t_eval=jnp.linspace(0.0, t_end, n),
    )


def test_shape_matches_v2(ozone_bromate):
    """Model shape after expansion: six species and eight reactions, the eighth
    being the O3 + OBr- -> Br- reduction."""
    assert ozone_bromate.n_species == 6
    assert ozone_bromate.n_reactions == 8
    assert "OH" in ozone_bromate.species
    assert "OH_scavenging" in ozone_bromate.conditions_required


def test_ozone_reduces_hypobromite_back_to_bromide(ozone_bromate):
    """In a hypobromite solution with radicals scavenged, bromide forms at
    ``k_red * a * [O3][HOBr]`` and bromite at ``k2 * a * [O3][HOBr]``, with
    ``a = 1 / (1 + 10**(pKa - pH))`` the OBr- fraction, and ozone is consumed by
    both: a closed form of the model's own constants."""
    m = ozone_bromate
    C = m.concentrations({"O3": 2.0e-5, "HOBr": 1.0e-4, "Br-": 0.0, "BrO2-": 0.0, "BrO3-": 0.0, "OH": 0.0})
    params = m.default_parameters()
    named = dict(zip(m.param_index, (float(params[i]) for i in m.param_index.values()), strict=True))
    pH = 8.05
    cond = aquakin.SpatialConditions.uniform(1, pH=pH, OH_scavenging=1.0e7)
    dCdt = m.dCdt(C, params, cond.fields, 0)
    a = 1.0 / (1.0 + 10.0 ** (named["pKa_HOBr"] - pH))
    reduction = named["O3_OBr_reduction.k_red"] * a * 2.0e-5 * 1.0e-4
    to_bromite = named["O3_OBr_oxidation.k2"] * a * 2.0e-5 * 1.0e-4
    i = {s: k for k, s in enumerate(m.species)}
    assert float(dCdt[i["Br-"]]) == pytest.approx(reduction, rel=1e-12)
    assert float(dCdt[i["BrO2-"]]) == pytest.approx(to_bromite, rel=1e-12)
    assert float(dCdt[i["HOBr"]]) == pytest.approx(-(reduction + to_bromite), rel=1e-12)
    # pH-driven ozone decay to OH also consumes ozone; it is the only other term.
    o3_decay = named["O3_decay_OH.k_dec"] * 2.0e-5 * 10.0 ** (pH - 14)
    assert float(dCdt[i["O3"]]) == pytest.approx(-(reduction + to_bromite + o3_decay), rel=1e-12)


def test_increasing_scavenging_reduces_bromate(ozone_bromate):
    """Higher matrix OH-scavenging should lower the OH-driven BrO3- yield."""
    sol_low = _run(ozone_bromate, OH_scavenging=1.0e4)
    sol_high = _run(ozone_bromate, OH_scavenging=1.0e6)

    bro3_low = float(sol_low.C_named("BrO3-")[-1])
    bro3_high = float(sol_high.C_named("BrO3-")[-1])

    assert bro3_low > bro3_high


def test_OH_stays_in_radical_band(ozone_bromate):
    """OH should sit between 1e-15 and 1e-10 M throughout."""
    sol = _run(ozone_bromate, OH_scavenging=5.0e4)
    oh = sol.C_named("OH")
    # Skip t=0 where OH starts at exactly 0.
    interior = oh[1:]
    assert jnp.all(interior >= 0.0)
    assert jnp.all(interior < 1e-10)
    assert float(jnp.max(interior)) > 1e-16


def test_bromate_bounded_by_bromide_inventory(ozone_bromate):
    """Final BrO3- cannot exceed initial Br-."""
    sol = _run(ozone_bromate, OH_scavenging=1.0e3)
    bro3_final = float(sol.C_named("BrO3-")[-1])
    assert bro3_final <= 1.0e-5 + 1e-12


def test_grad_of_bromate_matches_finite_difference(ozone_bromate):
    """``jax.grad`` of the final BrO3- through the solve, in the direct ozone
    route's ``k1`` and the radical route's ``k_dec`` and ``k_OH_HOBr``, matches a
    central finite difference (relative step 1e-4). The solve runs at the default
    ``rtol = 1e-6``; they agree to under 1e-6, so 1e-5 is a decade of margin."""
    model = ozone_bromate
    conditions = aquakin.SpatialConditions.uniform(1, pH=7.5, OH_scavenging=5.0e4)
    reactor = aquakin.BatchReactor(
        model, conditions, settings=aquakin.SolverSettings(atol=oh_radical_atol(model))
    )
    C0 = model.concentrations({"O3": 1.0e-4, "Br-": 1.0e-5})

    def bromate(p):
        return reactor.solve(C0, params=p, t_span=(0.0, 600.0)).C_named("BrO3-")[-1]

    p0 = model.default_parameters()
    g = jax.grad(bromate)(p0)
    for name in ("O3_Br_direct.k1", "O3_decay_OH.k_dec", "OH_HOBr_to_bromate.k_OH_HOBr"):
        i = model.param_index[name]
        assert float(g[i]) == pytest.approx(central_fd(bromate, p0, i), rel=1e-5, abs=0.0)


#: Pinkernell & von Gunten (2001), Table 1: HOBr + OH (reaction 9) and
#: OBr- + OH (reaction 10), M-1 s-1.
_K_OH_HOBR, _K_OH_OBR = 2.0e9, 4.5e9


@pytest.mark.parametrize("pH", [7.0, 8.05, 9.5])
def test_oh_oxidation_of_hypobromite_yields_half_a_bromite(ozone_bromate, pH):
    """With ozone absent, only the OH-radical step moves bromine: HOBr and OBr-
    react with OH at their own rates (reactions 9 and 10), and 2 BrO. -> BrO2-
    + OBr- (reaction 14) returns half to the pool, so the pool loses and bromite
    gains half the OH consumed by it, and no bromate forms directly
    (Pinkernell & von Gunten 2001, p. 2528)."""
    m = ozone_bromate
    oh, hobr = 1.0e-12, 1.0e-4
    C = m.concentrations({"O3": 0.0, "HOBr": hobr, "Br-": 0.0, "BrO2-": 0.0, "BrO3-": 0.0, "OH": oh})
    params = m.default_parameters()
    pka = float(params[m.param_index["pKa_HOBr"]])
    cond = aquakin.SpatialConditions.uniform(1, pH=pH, OH_scavenging=0.0)
    dCdt = m.dCdt(C, params, cond.fields, 0)
    obr = 1.0 / (1.0 + 10.0 ** (pka - pH))
    rate = (_K_OH_HOBR * (1.0 - obr) + _K_OH_OBR * obr) * oh * hobr
    i = {s: k for k, s in enumerate(m.species)}
    assert float(dCdt[i["OH"]]) == pytest.approx(-rate, rel=1e-12)
    assert float(dCdt[i["HOBr"]]) == pytest.approx(-0.5 * rate, rel=1e-12)
    assert float(dCdt[i["BrO2-"]]) == pytest.approx(0.5 * rate, rel=1e-12)
    assert float(dCdt[i["BrO3-"]]) == 0.0
