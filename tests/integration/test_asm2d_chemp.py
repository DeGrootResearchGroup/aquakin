"""ASM2d + saturation-index-driven chemical-P precipitation (`asm2d_chemp`).

Verifies the composition of the generalised precipitation engine with the full
ASM2d biology: ferric dosing precipitates phosphate by the aqueous saturation
index (computed from the free-ion activities at the operating pH) with the
bounded, differentiable supersaturation driver, replacing ASM2d's simple
empirical metal-hydroxide precipitation.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from tests.finite_difference import central_fd


def test_inherits_asm2d_and_swaps_the_precipitation_model(asm2d_chemp):
    # The simple ASM2d metal model is removed; the saturation-driven one added.
    assert "XMeOH" not in asm2d_chemp.species and "XMeP" not in asm2d_chemp.species
    assert "S_Fe3" in asm2d_chemp.species and "X_FePO4" in asm2d_chemp.species
    assert "Precipitation" not in asm2d_chemp.reaction_names           # the simple kPRE law
    assert "FePO4_precipitation" in asm2d_chemp.reaction_names
    # The biological core is inherited.
    assert "Aerobic_storage_of_XPP" in asm2d_chemp.reaction_names
    # The saturation engine exposes its derived SI / driver fields.
    for f in ("SI_FePO4", "R_FePO4", "SI_FeOH3", "R_FeOH3"):
        assert f in asm2d_chemp.derived_fields


def test_saturation_index_tracks_the_dose_and_pH(asm2d_chemp):
    params = asm2d_chemp.default_parameters()

    def fields(pH, fe):
        C = asm2d_chemp.concentrations({"SPO4": 15.0, "S_Fe3": fe, "X_FePO4": 1e-4,
                                "X_FeOH3": 1e-4, "SALK": 0.007}, base="zero")
        cond = aquakin.OperatingConditions(T=293.15, pH=pH)
        d = asm2d_chemp.derived_condition_fn(C, params, cond.fields, 0)
        return {k: float(v) for k, v in d.items()}

    # No metal -> massively undersaturated, driver pushes toward dissolution.
    f0 = fields(7.0, 0.0)
    assert f0["SI_FePO4"] < 0 and f0["R_FePO4"] < 0
    # Dosed metal -> supersaturated, driver near +1 (precipitation).
    fd = fields(7.0, 0.6)
    assert fd["SI_FePO4"] > 0 and fd["R_FePO4"] > 0.9
    # pH floor: as pH rises the hydroxide saturation grows faster than the
    # phosphate, diverting metal to Fe(OH)3 (worse chemical-P at higher pH).
    lo, hi = fields(6.5, 0.6), fields(8.0, 0.6)
    assert (hi["SI_FeOH3"] - hi["SI_FePO4"]) > (lo["SI_FeOH3"] - lo["SI_FePO4"])


# A realistic aerated mixed liquor (a near-zero state hits the inherited
# heterotroph-growth 0/0 in [SF]/([SA]+[SF])).
_MIXED_LIQUOR = {
    "SO2": 2.0, "SF": 2.0, "SA": 2.0, "SNH4": 5.0, "SNO3": 3.0, "SPO4": 15.0,
    "SI": 30.0, "SALK": 0.007, "XI": 800.0, "XS": 40.0, "XH": 1200.0,
    "XPAO": 300.0, "XPP": 80.0, "XPHA": 20.0, "XAUT": 80.0, "XTSS": 2800.0,
    "X_FePO4": 1e-4, "X_FeOH3": 1e-4,
}

_IRON = ("S_Fe3", "X_FePO4", "X_FeOH3")


def _iron(model, C):
    return sum(float(C[model.species_index[s]]) for s in _IRON)


def test_reaction_term_conserves_iron_at_the_default_state(asm2d_chemp):
    """Every process that touches iron moves it between the dissolved and solid
    pools one for one, so the net iron term is zero. At the default state the
    dissolved iron is 0 and the seed solids are 1e-6 mol/m3, so both seeds
    dissolve at ``R = -1``. ASM2d's positivity limiter once throttled the
    solids' loss by ``X / 1e-3`` but not the iron they released, creating about
    a thousand times more iron than dissolved."""
    d = asm2d_chemp.dCdt(
        asm2d_chemp.default_concentrations(),
        asm2d_chemp.default_parameters(),
        asm2d_chemp.default_conditions().fields,
        0,
    )
    released = float(d[asm2d_chemp.species_index["S_Fe3"]])
    # k_FePO4 * 1e-6 + k_FeOH3 * 1e-6 = (300 + 50) * 1e-6 per day, at R = -1
    # to far below this tolerance (SI is about -9 and -12).
    assert released == pytest.approx(3.5e-4, rel=1e-9)
    assert _iron(asm2d_chemp, d) == pytest.approx(0.0, abs=1e-12 * released)


@pytest.mark.parametrize("dose", [0.0, 0.6])
def test_batch_near_depletion_solves_and_conserves_iron(asm2d_chemp, dose):
    """Undosed, the seed solids dissolve until the dissolved iron reaches its
    solubility (about 1e-13 mol/m3) and then exchange iron through that tiny
    pool. Dosed above the phosphate present (0.6 mol Fe against 15 g/m3 P),
    precipitation drives SPO4 toward zero. Both batches complete within a
    modest step budget and conserve the total iron to round-off. With ASM2d's
    positivity limiter acting on the iron and the phosphate, both solves
    stalled and the limiter created iron."""
    cond = aquakin.OperatingConditions(T=293.15, pH=7.0)
    C0 = asm2d_chemp.concentrations({**_MIXED_LIQUOR, "S_Fe3": dose}, base="zero")
    r = aquakin.BatchReactor(
        asm2d_chemp,
        cond,
        settings=aquakin.SolverSettings(
            integrator=aquakin.IntegratorConfig(dtmax=1e-3, max_steps=20_000),
        ),
    )
    sol = r.solve(C0, t_span=(0.0, 0.3), t_eval=jnp.array([0.3]))
    start = _iron(asm2d_chemp, C0)
    assert start == pytest.approx(dose + 2e-4, rel=1e-12)
    assert _iron(asm2d_chemp, sol.C[-1]) == pytest.approx(start, rel=1e-10)


def _lowest_alkalinity(model, start):
    """The lowest alkalinity (mol/m3) over an hour in which 0.5 mol/m3 of
    ferric meets grown iron solids at ``start`` mol/m3 of alkalinity."""
    C0 = model.concentrations(
        {**_MIXED_LIQUOR, "S_Fe3": 0.5, "X_FePO4": 1.0, "X_FeOH3": 1.0, "SALK": start * 1e-3},
        base="zero",
    )
    reactor = aquakin.BatchReactor(
        model,
        aquakin.OperatingConditions(T=293.15, pH=7.0),
        settings=aquakin.SolverSettings(
            integrator=aquakin.IntegratorConfig(rtol=1e-7, atol=1e-9, max_steps=50_000),
        ),
    )
    t = jnp.linspace(0.0, 1.0 / 24.0, 121)
    return float(jnp.min(reactor.solve(C0, t_span=(0.0, float(t[-1])), t_eval=t).C_named("SALK"))) * 1e3


@pytest.mark.parametrize("start", [0.5, 0.2])
def test_dosed_iron_cannot_take_alkalinity_below_zero(asm2d_chemp, start):
    """Ferric precipitation takes 1.5 to 3 mol of alkalinity per mol of iron and
    has no alkalinity switch, so only the positivity limiter stops it. With
    alkalinity's own threshold it runs down to zero and no further; with
    alkalinity excluded from the limiter it goes below (#1761)."""
    assert _lowest_alkalinity(asm2d_chemp, start) >= -1e-6
    salk = asm2d_chemp.species_index["SALK"]
    excluded = dataclasses.replace(
        asm2d_chemp,
        positivity_excluded=(*asm2d_chemp.positivity_excluded, salk),
        positivity_thresholds=(),
    )
    assert _lowest_alkalinity(excluded, start) < -0.01


def test_ferric_precipitates_phosphate_conserving_P(asm2d_chemp):
    cond = aquakin.OperatingConditions(T=293.15, pH=7.0)

    def final(fe):
        C0 = asm2d_chemp.concentrations({**_MIXED_LIQUOR, "S_Fe3": fe}, base="zero")
        r = aquakin.BatchReactor(
            asm2d_chemp, cond, settings=aquakin.SolverSettings(
                integrator=aquakin.IntegratorConfig(dtmax=1e-3),
            ))
        sol = r.solve(C0, t_span=(0.0, 0.3), t_eval=jnp.array([0.3]))
        return (float(sol.C_named("SPO4")[-1]),
                float(sol.C_named("X_FePO4")[-1]),
                float(sol.C_named("S_Fe3")[-1]))

    p0, fp0, _ = final(0.0)
    pd, fpd, fe_left = final(0.6)
    # Ferric drives precipitation: FePO4 solid forms and the dosed metal is used.
    assert fpd > 0.5 and fe_left < 0.05
    # Chemical-P removes a substantial amount of phosphate from solution.
    assert pd < p0 - 10.0
    # The phosphate removed vs the no-dose case is accounted for by the P locked
    # into the FePO4 solid (P_MW = 31 g P / mol). The ~few-% residual is the
    # biology handling phosphorus differently at the lower SPO4 the dose creates
    # (the bio-P uptake responds to the dissolved phosphate), so this is a
    # roughly-conserving cross-run comparison, not an exact single-run balance.
    p_removed = p0 - pd
    p_in_solid = (fpd - fp0) * 31.0
    assert p_in_solid == pytest.approx(p_removed, rel=0.15)


def test_bounded_driver_is_differentiable(asm2d_chemp):
    """The bounded supersaturation driver R = tanh(SI/(2v)*ln10) is smooth, so
    jax.grad of the precipitation driver w.r.t. the ferric dose is finite and
    matches a central finite difference (the
    reason a dynamic solve of this model is differentiable -- the power-law
    driver of the ultra-insoluble metal phosphate would not be)."""
    params = asm2d_chemp.default_parameters()
    cond = aquakin.OperatingConditions(T=293.15, pH=7.0)
    fe_idx = asm2d_chemp.species_index["S_Fe3"]

    def driver(fe):
        C = asm2d_chemp.concentrations({"SPO4": 15.0, "X_FePO4": 1e-4, "X_FeOH3": 1e-4,
                                "SALK": 0.007}, base="zero").at[fe_idx].set(fe)
        return asm2d_chemp.derived_condition_fn(C, params, cond.fields, 0)["R_FePO4"]

    g = float(jax.grad(driver)(0.3))
    assert np.isfinite(g)
    # No solve, but R ~ 1 - 1e-6 here, deep in the tanh's saturation, which
    # squeezes the usable step: below h ~ 1e-4 the change in R is too few ulps
    # for round-off, while sech**2 is steep enough that truncation (as h**2)
    # is 6e-7 relative at h = 3e-4, the step taken.
    fd = central_fd(lambda fe: driver(fe[0]), jnp.asarray([0.3]), 0, rel_step=1e-3)
    assert g == pytest.approx(fd, rel=1e-5)



@pytest.mark.parametrize("reaction,solid,charge_removed", [
    # Fe3+ (+3) with phosphate (ASM2d's -1.5 per mol P at its pH) leaves solution.
    ("FePO4_precipitation", "X_FePO4", 3.0 - 1.5),
    # Fe3+ + 3 H2O -> Fe(OH)3 + 3 H+.
    ("FeOH3_precipitation", "X_FeOH3", 3.0),
])
def test_ferric_precipitation_takes_alkalinity(asm2d_chemp, reaction, solid, charge_removed):
    """Per mole of solid formed, the precipitation takes the alkalinity (kmol/m3)
    of the charge leaving solution, so ferric dosing lowers SALK (#1484)."""
    S = np.asarray(asm2d_chemp.compute_stoich(asm2d_chemp.default_parameters()))
    row = S[asm2d_chemp.reaction_names.index(reaction)]
    si = asm2d_chemp.species_index
    assert row[si[solid]] == 1.0
    assert row[si["SALK"]] == pytest.approx(-charge_removed * 1e-3, rel=1e-12)
