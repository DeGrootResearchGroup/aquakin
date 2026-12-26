"""Algebraic mineral-equilibrium reduction + bounded-driver kinetics (issue #295).

The kinetic power-law precipitation of a very insoluble mineral (a metal
phosphate at SI ~ 14) has a ~1e13 rate Jacobian, so the forward solve is fine but
no sensitivity / gradient method survives the transient. Two opt-in alternatives
restore differentiability while leaving the default power-law model untouched:

* **algebraic equilibrium** (``mode: equilibrium``): solve the precipitation
  equilibrium directly and project onto it (``model.precipitation_equilibrium``)
  -- exact, fast, differentiable via the implicit function theorem; and
* **bounded-driver kinetics** (``supersaturation_form: bounded``): a non-stiff
  rate form whose Jacobian is ~k, so a *dynamic* reactor solve is differentiable
  and relaxes to the same equilibrium.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import SpatialConditions
from aquakin.integrate._solver import StepBudgetError, StepCollapseError

_EQ = "precipitation_metal_phosphate_equilibrium"
_BD = "precipitation_metal_phosphate_bounded"
_KIN = "precipitation_metal_phosphate"


def _ph_T(pH, T=293.15):
    return SpatialConditions(fields={"pH": jnp.array([pH]), "T": jnp.array([T])})


# --- A: algebraic equilibrium projection -------------------------------------

def test_projection_conserves_mass_and_hits_solubility():
    net = aquakin.load_model(_EQ)
    si = net.species_index
    C0 = net.default_concentrations()
    Ceq = net.precipitation_equilibrium()

    # Total Fe and PO4 (dissolved + bound in solids) are conserved exactly.
    def total(state, ion, solids):
        return float(state[si[ion]] + sum(state[si[s]] for s in solids))
    assert total(Ceq, "S_Fe3", ["X_FePO4", "X_FeOH3"]) == pytest.approx(
        total(C0, "S_Fe3", ["X_FePO4", "X_FeOH3"]), rel=1e-5)
    assert total(Ceq, "S_PO4", ["X_FePO4", "X_AlPO4"]) == pytest.approx(
        total(C0, "S_PO4", ["X_FePO4", "X_AlPO4"]), rel=1e-5)

    # The present phases sit on their solubility (SI ~ 0): a tiny further
    # projection of the projected state does not move it.
    Ceq2 = net.precipitation_equilibrium(Ceq)
    assert float(jnp.max(jnp.abs(Ceq2 - Ceq))) < 1e-3


def test_projection_pH_trend():
    # Chemical-P removal worsens at higher pH (Fe(OH)3 outcompetes FePO4 for Fe).
    net = aquakin.load_model(_EQ)
    i = net.species_index["S_PO4"]
    resid = [float(net.precipitation_equilibrium(conditions=_ph_T(ph))[i])
             for ph in (6.0, 7.0, 8.0)]
    assert resid[0] < resid[1] < resid[2]


def test_projection_is_differentiable_in_dose_and_pH():
    net = aquakin.load_model(_EQ)
    si = net.species_index

    def resP(args):
        Fe, pH = args
        C = net.default_concentrations().at[si["S_Fe3"]].set(Fe)
        return net.precipitation_equilibrium(C, _ph_T(pH))[si["S_PO4"]]

    g = jax.grad(resP)((2.0, 7.0))
    assert np.all(np.isfinite(np.asarray(g)))
    # pH sensitivity is the strong one (more OH- -> more Fe(OH)3 -> more residual P).
    assert float(g[1]) > 0.0
    # Both partials match central differences of the projection (step 1e-4).
    # With Fe(OH)3 present the free Fe3+ is pinned by pH, so the residual P is
    # independent of the dose: that partial is zero to within the projection's
    # own precision (~4e-8 against a pH partial of ~5), hence the absolute term.
    h = 1e-4
    fd = [(float(resP((2.0 + h, 7.0))) - float(resP((2.0 - h, 7.0)))) / (2.0 * h),
          (float(resP((2.0, 7.0 + h))) - float(resP((2.0, 7.0 - h)))) / (2.0 * h)]
    assert [float(x) for x in g] == pytest.approx(fd, rel=1e-4, abs=1e-6)


def test_projection_requires_equilibrium_minerals():
    # The kinetic model has no mode: equilibrium minerals -> clear error.
    net = aquakin.load_model(_KIN)
    assert net.precipitation_equilibrium_fn is None
    with pytest.raises(ValueError, match="mode: equilibrium"):
        net.precipitation_equilibrium()


# --- C: bounded-driver kinetics (differentiable dynamics) --------------------

def test_bounded_jacobian_is_tame():
    net = aquakin.load_model(_BD)
    cond = net.default_conditions()
    C0 = net.default_concentrations()
    p = net.default_parameters()
    J = jax.jacfwd(lambda C: net.dCdt(C, p, cond.fields, 0))(C0)
    # ~k (here 200), not the ~1e13 of the power law.
    assert float(jnp.max(jnp.abs(J))) < 1e4


def test_kinetic_default_is_unchanged():
    # The default (power-law) model keeps its huge R -- the documented limitation.
    net = aquakin.load_model(_KIN)
    cond = net.default_conditions()
    d = net.derived_condition_fn(net.default_concentrations(),
                                 net.default_parameters(), cond.fields, 0)
    assert float(d["R_FePO4"]) > 1e10


@pytest.mark.parametrize("pH", [7.4, 7.6])
def test_bounded_batch_solve_completes_through_the_iron_kink_with_persistent_newton(pH):
    """Above pH 7.3 the dosed Fe3+ falls from ~1e-3 to its Fe(OH)3 solubility
    (below 1e-12 mol/m3) at the rate ceiling, and the Fe rate turns there with a
    Jacobian ~1e15. At the golden-number tolerances the default solve stalls
    there (the default two-iteration stage solve rejects every representable
    step), and its error names ``persistent_newton``. Following that advice the
    solve gets through, agrees with a looser solve and conserves Fe and P."""
    net = aquakin.load_model(_BD)
    si = net.species_index
    C0 = net.concentrations({"S_Fe3": 2.0})
    p = net.default_parameters()

    def end_state(rtol, atol, integrator):
        settings = aquakin.SolverSettings(rtol=rtol, atol=atol, integrator=integrator)
        r = aquakin.BatchReactor(net, _ph_T(pH), settings=settings)
        sol = r.solve(C0, params=p, t_span=(0.0, 0.1), t_eval=jnp.asarray([0.1]))
        return np.asarray(sol.C)[-1]

    # The step size collapses within ~3,000 steps; a 10,000-step budget shows
    # the stall without spending the default 100,000.
    with pytest.raises(StepBudgetError, match=r"IntegratorConfig\(persistent_newton=True\)"):
        end_state(1e-9, 1e-11, aquakin.IntegratorConfig(max_steps=10_000))

    persistent = aquakin.IntegratorConfig(persistent_newton=True)
    tight = end_state(1e-9, 1e-11, persistent)
    loose = end_state(1e-7, 1e-9, persistent)
    # The two solves agree on every species above the loose solve's atol, to a
    # tolerance two decades above the loose rtol.
    big = np.abs(tight) > 1e-6
    np.testing.assert_allclose(tight[big], loose[big], rtol=1e-5, atol=0)
    # The dosed iron has gone into the solids: dissolved Fe sits at its
    # hydroxide solubility, far below the 2 mol/m3 dosed.
    assert 0.0 < tight[si["S_Fe3"]] < 1e-12

    def total(state, ion, solids):
        return state[si[ion]] + sum(state[si[s]] for s in solids)

    for ion, solids in (("S_Fe3", ("X_FePO4", "X_FeOH3")), ("S_PO4", ("X_FePO4", "X_AlPO4"))):
        assert total(tight, ion, solids) == pytest.approx(
            float(total(np.asarray(C0), ion, solids)), rel=1e-12, abs=0
        )


def test_bounded_solves_get_past_their_equilibrium_with_the_default_settings():
    """Issue #1687: once the dosed iron and phosphate have settled onto their
    solubilities the stage corrections are round-off, and a stage test that reads
    a growing round-off correction as divergence rejects every step: this solve
    and its forward sensitivity then use up any step budget before 5 d. With the
    default settings both finish within 10,000 steps, and the state is the
    algebraic equilibrium of the same dose."""
    net = aquakin.load_model(_BD)
    dose = {"S_Fe3": 6.0, "S_PO4": 4.0, "S_Al": 0.0}
    C0, params, cond = net.concentrations(dose), net.default_parameters(), _ph_T(6.0, 298.15)
    settings = aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(max_steps=10_000))
    reactor = aquakin.BatchReactor(net, cond, settings=settings)
    kw = dict(params=params, t_span=(0.0, 5.0), t_eval=jnp.asarray([5.0]))

    end = np.asarray(reactor.solve(C0, **kw).C)[-1]
    eq_net = aquakin.load_model(_EQ)
    eq = np.asarray(eq_net.precipitation_equilibrium(
        eq_net.concentrations(dose), cond))
    for name in ("S_Fe3", "S_PO4", "X_FePO4", "X_FeOH3"):
        assert end[net.species_index[name]] == pytest.approx(
            eq[eq_net.species_index[name]], rel=1e-4, abs=0), name

    # At equilibrium the state no longer depends on how fast the solid formed.
    sol, S = reactor.solve_sensitivity(C0, sens_params=["k_FePO4"], **kw)
    np.testing.assert_allclose(np.asarray(sol.C)[-1], end, rtol=1e-5, atol=1e-9)
    assert np.abs(np.asarray(S)[-1]).max() < 1e-8


@pytest.mark.parametrize(
    "model, dose, rtol, phosphate, molar_mass",
    [
        (_BD, {"S_Fe3": 5.0, "S_PO4": 2.0}, 1e-6, "S_PO4", 1.0),
        (
            "asm2d_chemp",
            {"S_Fe3": 6.0, "SPO4": 124.0, "SALK": 0.1, "X_FePO4": 1e-6, "X_FeOH3": 1e-6},
            1e-5, "SPO4", 31.0,
        ),
    ],
    ids=["bounded", "asm2d_chemp"],
)
def test_a_dosed_batch_reaches_the_coexistence_line_without_stalling(
    model, dose, rtol, phosphate, molar_mass
):
    """Issue #1660: a ferric dose in excess of the phosphate stopped with a
    ``StepBudgetError`` after both minerals had settled. The phosphate left is
    fixed by the two minerals together, so it does not depend on the dose: in both
    models, which share the two solubilities, it is what the algebraic
    equilibrium leaves (mol/m3; ``asm2d_chemp`` counts g P/m3)."""
    net = aquakin.load_model(model)
    base = net.concentrations(dose) if model == _BD else net.concentrations(dose, base="zero")
    settings = aquakin.SolverSettings(
        rtol=rtol, integrator=aquakin.IntegratorConfig(max_steps=20_000)
    )
    cond = net.default_conditions().with_(pH=6.0, T=298.15)
    reactor = aquakin.BatchReactor(net, cond, settings=settings)
    sol = reactor.solve(base, t_span=(0.0, 5.0), t_eval=jnp.asarray([5.0]),
                        params=net.default_parameters())
    eq_net = aquakin.load_model(_EQ)
    eq = eq_net.precipitation_equilibrium(
        eq_net.concentrations({"S_Fe3": 5.0, "S_PO4": 2.0, "S_Al": 0.0}), _ph_T(6.0, 298.15)
    )
    left = molar_mass * float(eq[eq_net.species_index["S_PO4"]])
    assert float(sol.C_named(phosphate)[-1]) == pytest.approx(left, rel=1e-4, abs=0)


def test_bounded_sensitivity_across_the_iron_kink_reports_a_collapsed_step_size():
    """Issue #1401: at pH 7.2 the forward sensitivity to ``k_FePO4`` jumps at the
    iron kink (t ~ 0.046 d) within ~1e-15 d, below the floating-point spacing
    of ``t`` there (~7e-18 d per step of a few spacings), so its step size
    collapses even with ``persistent_newton``, while the plain solve completes
    (the test above). The error says so, at that time, instead of only "out of
    steps". A 2,000-step budget reaches the collapse without spending the
    default 100,000; the run is mostly the compile (~7 s). Its advice, a
    central finite difference of ``solve``, is the checked example in the
    sensitivity guide's "Derivatives across a sharp kink"."""
    net = aquakin.load_model(_BD)
    settings = aquakin.SolverSettings(
        rtol=1e-6, integrator=aquakin.IntegratorConfig(persistent_newton=True, max_steps=2_000)
    )
    reactor = aquakin.BatchReactor(net, _ph_T(7.2), settings=settings)
    with pytest.raises(StepCollapseError, match=r"stopped advancing.* at t ~ 0\.046") as info:
        reactor.solve_sensitivity(
            net.concentrations({"S_Fe3": 2.0}), params=net.default_parameters(),
            t_span=(0.0, 0.1), sens_params=["k_FePO4"],
        )
    assert isinstance(info.value, StepBudgetError)
    assert "Derivatives across a sharp kink" in str(info.value)


@pytest.mark.slow
def test_bounded_dynamic_solve_is_differentiable():
    # The headline #295 win for the dynamic case: a reverse gradient through the
    # time integration of the ultra-insoluble model is finite (the power-law
    # model's is non-finite). Use a short span so the rate constant still moves
    # the output (at equilibrium the endpoint is k-independent).
    net = aquakin.load_model(_BD)
    cond = net.default_conditions()
    C0 = net.default_concentrations()
    p = net.default_parameters()
    r = aquakin.BatchReactor(net, cond)

    def loss(pp):
        s = r.solve(C0, params=pp, t_span=(0.0, 5e-3), t_eval=jnp.array([5e-3]))
        return jnp.sum(s.C_named("S_PO4"))

    g = jax.grad(loss)(p)
    assert np.all(np.isfinite(np.asarray(g)))
    # The most influential parameter's partial matches a central difference.
    i = int(np.argmax(np.abs(np.asarray(g * p))))
    assert float(g[i]) != 0.0
    h = 1e-4 * float(p[i])
    fd = (float(loss(p.at[i].add(h))) - float(loss(p.at[i].add(-h)))) / (2.0 * h)
    assert float(g[i]) == pytest.approx(fd, rel=1e-4)


@pytest.mark.slow
def test_bounded_dynamics_relax_to_the_projection_equilibrium():
    # A long bounded-driver solve reaches the same equilibrium the algebraic
    # projection gives directly (cross-validates A and C).
    bd = aquakin.load_model(_BD)
    eq = aquakin.load_model(_EQ)
    r = aquakin.BatchReactor(bd, bd.default_conditions())
    sol = r.solve(bd.default_concentrations(), params=bd.default_parameters(),
                  t_span=(0.0, 20.0), t_eval=jnp.array([20.0]))
    target = float(eq.precipitation_equilibrium()[eq.species_index["S_PO4"]])
    assert float(sol.C_named("S_PO4")[-1]) == pytest.approx(target, abs=0.02)


# --- the algebraic solver core ----------------------------------------------

def test_equilibrium_solver_satisfies_complementarity():
    # At the solved equilibrium every precipitated mineral is on its solubility
    # (SI ~ 0) and every absent one is undersaturated (SI < 0).
    net = aquakin.load_model(_EQ)
    si = net.species_index
    cond = net.default_conditions()
    Ceq = net.precipitation_equilibrium()
    p = net.default_parameters()
    derived = net.derived_condition_fn(Ceq, p, cond.fields, 0)
    # Fe phosphate + Fe hydroxide are present at pH 7; Al phases are absent (no Al).
    assert float(Ceq[si["X_FePO4"]]) > 1e-3
    assert float(Ceq[si["X_FeOH3"]]) > 1e-3
    assert float(Ceq[si["X_AlPO4"]]) < 1e-3
    # SI of the present phases is ~0 (they re-solve to themselves, see derived).
    assert "Xeq_FePO4" in derived


# Each conserved ion, the equilibrium solids holding it and the minerals made of
# it (the kinetic and equilibrium models declare the same chemistry).
_HELD_IN = {"S_Fe3": ("X_FePO4", "X_FeOH3"), "S_Al": ("X_AlPO4", "X_AlOH3"),
            "S_PO4": ("X_FePO4", "X_AlPO4")}
_MADE_OF = {"FePO4": ("S_Fe3", "S_PO4"), "AlPO4": ("S_Al", "S_PO4"),
            "FeOH3": ("S_Fe3",), "AlOH3": ("S_Al",)}


def test_projection_meets_the_equilibrium_conditions_over_random_states():
    """At 2000 random compositions, pH and temperatures (#1014): every total is
    conserved, nothing dissolved goes negative, no mineral is supersaturated and
    every mineral present is on its solubility. The saturation indices are the
    kinetic model's, computed from the projected state by its own engine."""
    eq, kin = aquakin.load_model(_EQ), aquakin.load_model(_KIN)
    assert eq.species == kin.species
    rng = np.random.default_rng(0)
    n = 2000
    C = 10.0 ** rng.uniform(-8.0, 3.0, size=(n, eq.n_species))
    C[rng.random(C.shape) < 0.3] = 0.0
    pH, T = rng.uniform(4.0, 10.0, n), rng.uniform(278.0, 308.0, n)
    p_kin = kin.default_parameters()

    def project(c, ph, t):
        cond = {"pH": jnp.atleast_1d(ph), "T": jnp.atleast_1d(t)}
        out = eq.precipitation_equilibrium_fn(c, cond, 0)
        si = kin.derived_condition_fn(out, p_kin, cond, 0)
        return out, jnp.stack([si[f"SI_{m}"] for m in _MADE_OF])

    out, si = (np.asarray(a) for a in jax.jit(jax.vmap(project))(C, pH, T))
    assert np.all(np.isfinite(out))
    i = eq.species_index
    totals = {}
    for ion, solids in _HELD_IN.items():
        idx = [i[ion], *(i[x] for x in solids)]
        totals[ion] = C[:, idx].sum(axis=1)
        np.testing.assert_allclose(out[:, idx].sum(axis=1), totals[ion], rtol=1e-12)
        # The projection rebuilds the dissolved ion as total minus solids, so a
        # nearly wholly precipitated ion is known to the round-off of its total.
        assert np.all(out[:, i[ion]] >= -1e-14 * totals[ion])
    # That round-off, relative to the dissolved amount, bounds the error of each
    # saturation index (log10 units) beyond the solve's own 1e-6.
    rel = {ion: 1e-15 * totals[ion] / np.maximum(out[:, i[ion]], 1e-300) for ion in _HELD_IN}
    tol = np.stack([1e-6 + sum(rel[ion] for ion in ions) / np.log(10.0)
                    for ions in _MADE_OF.values()], axis=1)
    present = np.stack([out[:, i[f"X_{m}"]] for m in _MADE_OF], axis=1) > 1e-10 * C.sum(axis=1)[:, None]
    assert np.all(si <= tol)
    assert np.all(~present | (si >= -tol))


# --- van't Hoff Ksp(T) in the equilibrium solver ----------------------------

def _moderate_equilibrium_yaml(dH_sp):
    # A moderately-soluble 1:1 mineral (two free ions, no pH fraction, no activity
    # correction) so the only temperature dependence is the van't Hoff Ksp(T):
    # at equilibrium [M][A]/1e6 = Ksp(T), and with M=A by symmetry the residual
    # ion scales as sqrt(Ksp(T)).
    return f"""
model: {{name: vh, version: "1.0", description: x}}
species:
  - {{name: S_M, default_concentration: 1.0, units: "mol/m3"}}
  - {{name: S_A, default_concentration: 1.0, units: "mol/m3"}}
  - {{name: X_MA, default_concentration: 1.0e-4, units: "mol/m3"}}
conditions:
  - {{name: T, units: K, default: 293.15}}
  - {{name: pH, default: 7.0}}
clip_negative_states: true
precipitation:
  pH_field: pH
  temperature_field: T
  temperature_units: kelvin
  activity_model: none
  minerals:
    - name: MA
      pKsp: 8.0
      dH_sp: {dH_sp}
      mode: equilibrium
      solid: X_MA
      ions:
        - {{species: S_M, molar_mass: 1000, count: 1, charge: 2}}
        - {{species: S_A, molar_mass: 1000, count: 1, charge: 1}}
reactions:
  - {{name: r, rate: "{{Xeq_MA}}", stoichiometry: {{S_M: -1, S_A: -1, X_MA: 1}}}}
"""


def test_vant_hoff_shifts_equilibrium_with_temperature(tmp_path):
    import math

    from aquakin.core.temperature import R_GAS as _R_SI

    def residual_M(dH, T):
        f = tmp_path / f"vh_{dH}.yaml"
        f.write_text(_moderate_equilibrium_yaml(dH), encoding="utf-8")
        net = aquakin.load_model_from_file(f)
        cond = SpatialConditions(fields={"pH": jnp.array([7.0]), "T": jnp.array([T])})
        return float(net.precipitation_equilibrium(conditions=cond)[net.species_index["S_M"]])

    T_lo, T_hi = 283.15, 303.15
    # dH = 0: Ksp is temperature-independent, so the residual is unchanged.
    assert residual_M(0.0, T_lo) == pytest.approx(residual_M(0.0, T_hi), rel=1e-4)

    # dH > 0: the residual ion tracks sqrt(Ksp(T)); the ratio across two
    # temperatures equals the analytic van't Hoff factor exp(0.5*dH*Δ(1/T)/R).
    dH = 40000.0
    lo, hi = residual_M(dH, T_lo), residual_M(dH, T_hi)
    expected_ratio = math.exp(0.5 * dH * (1.0 / T_lo - 1.0 / T_hi) / _R_SI)
    assert lo != pytest.approx(hi, rel=1e-3)         # genuinely temperature-shifted
    assert (hi / lo) == pytest.approx(expected_ratio, rel=2e-3)


# --- schema validation ------------------------------------------------------

def test_equilibrium_mode_requires_solid(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("""
model: {name: bad, version: "1.0", description: x}
species:
  - {name: S_M, default_concentration: 1.0}
  - {name: S_P, default_concentration: 1.0}
conditions:
  - {name: T, units: K, default: 293.15}
  - {name: pH, default: 7.0}
precipitation:
  minerals:
    - name: MP
      pKsp: 20.0
      mode: equilibrium
      ions:
        - {species: S_M, count: 1, charge: 2}
        - {species: S_P, count: 1, charge: 3, fraction: phosphate}
reactions:
  - {name: r, rate: "1.0", stoichiometry: {S_M: -1}}
""", encoding="utf-8")
    with pytest.raises(ValueError, match="needs a 'solid:'"):
        aquakin.load_model_from_file(p)


def test_invalid_supersaturation_form(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("""
model: {name: bad2, version: "1.0", description: x}
species:
  - {name: S_M, default_concentration: 1.0}
conditions:
  - {name: T, units: K, default: 293.15}
  - {name: pH, default: 7.0}
precipitation:
  minerals:
    - name: M
      pKsp: 10.0
      supersaturation_form: sideways
      ions:
        - {species: S_M, count: 1, charge: 2}
reactions:
  - {name: r, rate: "1.0", stoichiometry: {S_M: -1}}
""", encoding="utf-8")
    with pytest.raises(ValueError, match="supersaturation_form"):
        aquakin.load_model_from_file(p)
