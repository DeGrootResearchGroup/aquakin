"""BSM1 plant integration tests.

Verifies the end-to-end behaviour of the BSM1 reference plant under
constant and dynamic influent. Since the shipped influent CSVs are
synthesised (not the canonical IWA files), the tests assert on the
*qualitative* BSM1 behaviour — nitrification active, biomass alive,
flow balance, an AD gradient checked against a finite difference —
rather than on absolute EQI / OCI values that would need the canonical
files for ~1% comparison.
"""

import jax
import jax.numpy as jnp
import pytest

import aquakin
from aquakin import (
    BSM1Evaluation,
    derived_TSS,
    effluent_averages,
    effluent_quality_index,
    evaluate_bsm1,
)
from aquakin.plant import PlantSolution
from aquakin.plant.bsm import bsm1_warm_start, build_bsm1, load_bsm1_influent
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.steady_report import SteadyStateWarning

# Each test is marked slow on its own: most solve the full BSM1 plant (5
# reactors + clarifier + recycles) and run in the merge-to-main suite.


@pytest.fixture(scope="module")
def constant_influent(asm1):
    """Constant inlet at the documented BSM1 average composition."""
    from aquakin.plant.bsm.bsm1 import BSM1_Q_AVG
    n_t = 2
    t = jnp.asarray([0.0, 100.0])
    Q = jnp.full((n_t,), BSM1_Q_AVG)
    # The documented Table 5.1 inlet composition (rest = model defaults).
    C0 = asm1.concentrations({
        "SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32,
        "XB_H": 28.17, "XB_A": 0.0, "XP": 0.0,
        "SO": 0.0, "SNO": 0.0, "SNH": 31.56,
        "SND": 6.95, "XND": 10.59, "SALK": 7.0,
    })
    C = jnp.tile(C0, (n_t, 1))
    return InfluentSeries(t=t, Q=Q, C=C, model=asm1)


def _run(plant, t_end=30.0, n_save=4, **kwargs):
    return plant.solve(
        t_span=(0.0, t_end),
        t_eval=jnp.linspace(0.0, t_end, n_save),
        rtol=1e-4, atol=1e-3,
        **kwargs,
    )


@pytest.fixture(scope="module")
def bsm1_plant(asm1, constant_influent):
    """BSM1 under the constant influent, shared by the tests that only solve it
    (``plant.solve`` does not mutate the plant)."""
    plant = build_bsm1(model=asm1)
    plant.add_influent("feed", constant_influent, to="inlet_mix.fresh")
    return plant


@pytest.fixture(scope="module")
def sol_10d(bsm1_plant):
    """The 10-day constant-influent solve saved daily (11 points). The tests
    that read only the end point share it with the metric tests that average
    over the whole window: the save times do not change the adaptive step
    sequence, so the end point is the same as on a coarser grid."""
    return _run(bsm1_plant, t_end=10.0, n_save=11)


@pytest.fixture(scope="module")
def sol_15d(bsm1_plant):
    """The 15-day constant-influent solve (4 save points)."""
    return _run(bsm1_plant, t_end=15.0)


@pytest.mark.slow
def test_bsm1_builds_and_solves(sol_10d):
    sol = sol_10d
    assert jnp.all(jnp.isfinite(sol.state))


@pytest.mark.slow
@pytest.mark.parametrize("use_takacs", [False, True])
def test_recycle_presolve_makes_mopup_passes_irrelevant(
    asm1, constant_influent, use_takacs
):
    """The recycle back-edges are seeded with their *exact* affine fixed point
    (``_resolve_recycle_concentrations``) before the Gauss-Seidel mop-up, so the
    BSM1 RHS is identical at 1, 2 and 10 mop-up passes -- the seed is already the
    answer, and the pass count does no work. (Before the pre-solve this needed 2
    passes; now it is exact at any count, gain-independent.)"""
    import numpy as np

    plant = build_bsm1(model=asm1, use_takacs=use_takacs)
    plant.add_influent("feed", constant_influent, to="inlet_mix.fresh")
    y0 = plant.initial_state()

    def dstate(n):
        plant.recycle_passes = n
        return np.asarray(plant.derivative(y0))

    d1, d2, d10 = dstate(1), dstate(2), dstate(10)
    tol = 1e-6 * (np.linalg.norm(d10) + 1.0)
    assert np.allclose(d1, d10, rtol=1e-8, atol=tol)
    assert np.allclose(d2, d10, rtol=1e-8, atol=tol)


def test_recycle_passes_validated_and_configurable(asm1):
    from aquakin.plant import Plant

    with pytest.raises(ValueError, match="recycle_passes must be >= 1"):
        Plant("p", time_unit="d", recycle_passes=0)
    assert Plant("p", time_unit="d", recycle_passes=5).recycle_passes == 5
    assert Plant("p", time_unit="d").recycle_passes == 3  # default


@pytest.mark.slow
def test_bsm1_nitrification_active(sol_15d):
    """Under aerobic conditions in tank 5, NH4 should be largely oxidised."""
    sol = sol_15d
    tank5_SNH = float(sol.C_named("tank5", "SNH")[-1])
    tank5_SNO = float(sol.C_named("tank5", "SNO")[-1])
    # Influent SNH = 31.56; tank 5 SNH should be <50% of that.
    assert tank5_SNH < 0.5 * 31.56, f"SNH not nitrified: {tank5_SNH}"
    assert tank5_SNO > 1.0, f"SNO not produced: {tank5_SNO}"


@pytest.mark.slow
def test_bsm1_biomass_sustained(sol_15d):
    """RAS recycle should keep biomass concentrations elevated."""
    sol = sol_15d
    # Heterotrophic biomass should grow well above the influent value
    # (which is 28.17) via the recycled mass.
    xbh = float(sol.C_named("tank3", "XB_H")[-1])
    assert xbh > 500.0, f"XB_H washed out: {xbh}"
    # Autotrophs must persist for nitrification to happen.
    xba = float(sol.C_named("tank5", "XB_A")[-1])
    assert xba > 10.0, f"XB_A washed out: {xba}"


@pytest.mark.slow
def test_bsm1_aerobic_anoxic_separation(sol_10d):
    """Aerobic tanks should have positive SO; anoxic tanks ~zero."""
    sol = sol_10d
    so1 = float(sol.C_named("tank1", "SO")[-1])
    so3 = float(sol.C_named("tank3", "SO")[-1])
    so5 = float(sol.C_named("tank5", "SO")[-1])
    assert so1 < 0.1, f"anoxic tank 1 has DO: {so1}"
    # Aerobic tanks must have non-trivial DO. Tank 3 (first aerobic) often
    # sits near 0.3-0.5 mg/L with open-loop kLa under heavy load; tank 5
    # tends higher because by then most of the BOD has been consumed.
    assert so3 > 0.1, f"aerobic tank 3 starved: {so3}"
    assert so5 > 0.1, f"aerobic tank 5 starved: {so5}"
    # Either way, aerobic tanks must be much higher than the anoxic.
    assert so3 > 5 * so1
    assert so5 > 5 * so1


@pytest.mark.slow
def test_bsm1_grad_through_plant(bsm1_plant):
    """jax.grad through plant.solve is finite and its derivative along the
    autotroph growth rate ``muA`` matches a central finite difference."""
    plant = bsm1_plant

    def loss(params):
        # The default reverse-mode gradient (diff.method="stable", the cap-free
        # hand-written discrete adjoint) stays finite on this stiff plant with no
        # dtmax cap -- the cap was only ever needed by the old through-the-solve
        # adjoint (diff.method="through_solve").
        sol = plant.solve(
            t_span=(0.0, 5.0), t_eval=jnp.asarray([0.0, 5.0]),
            params=params, rtol=1e-3, atol=1e-2,
        )
        # Sum SNO across all tanks at endpoint (a quantity that depends
        # on every nitrification-related parameter).
        total = jnp.zeros(())
        for name in ("tank1", "tank2", "tank3", "tank4", "tank5"):
            total = total + sol.C_named(name, "SNO")[-1]
        return total

    p0 = plant.default_parameters()
    g = jax.grad(loss)(p0)
    assert jnp.all(jnp.isfinite(g))

    # A relative step in muA: v = muA e_muA, so g . v = muA dL/dmuA.
    i = plant.parameter_index("asm1.muA")
    v = jnp.zeros_like(p0).at[i].set(p0[i])
    h = 0.03
    fd = (float(loss(p0 + h * v)) - float(loss(p0 - h * v))) / (2.0 * h)
    # The step's truncation error is about 0.2% (2% at h = 0.1, scaling as h^2)
    # and the adaptive solve at rtol = 1e-3 leaves a few 1e-3 of noise in the
    # loss, about 0.3% of the difference at this step. 2e-2 sits well above
    # both; a smaller step lets the solver noise dominate.
    assert float(g @ v) == pytest.approx(fd, rel=2e-2)


@pytest.mark.slow
def test_bsm1_takacs_reaches_steady_state(asm1, constant_influent):
    """The full Takács 1-D clarifier plant integrates to the correct BSM1
    steady state (not just the fast stateless IdealClarifier). This exercises
    the decoupled recycle-flow resolution: without it the high-gain recycle
    flow loop is under-resolved, the underflow is starved, and the plant washes
    out. The Takács result should match the IdealClarifier's healthy steady
    state."""
    plant = build_bsm1(model=asm1, use_takacs=True)
    plant.add_influent("feed", constant_influent, to="inlet_mix.fresh")
    sol = plant.solve(
        t_span=(0.0, 150.0), t_eval=jnp.asarray([0.0, 150.0]),
        rtol=1e-4, atol=1e-3,
        integrator=aquakin.IntegratorConfig(max_steps=300_000),
    )
    assert jnp.all(jnp.isfinite(sol.state))
    # Healthy steady state (not washed out): elevated biomass, nitrified.
    assert float(sol.C_named("tank5", "XB_H")[-1]) > 1000.0
    assert float(sol.C_named("tank5", "SNH")[-1]) < 5.0
    assert float(sol.C_named("tank5", "SNO")[-1]) > 1.0


@pytest.mark.slow
def test_bsm1_dry_weather_runs(asm1):
    """The dry-weather influent CSV drives the plant efficiently to a healthy
    state. This is the dynamic-influent counterpart of the steady-state test
    and the regression guard for the recycle-flow-control fix: the recycle
    pumps (internal recycle, RAS, wastage) deliver fixed setpoint flows, so the
    throughput tracks the influent smoothly instead of the near-singular
    fixed-fraction gain that blew the throughput up to ~20x Qin and made the
    monolithic solve hit the step ceiling under diurnal forcing (issue #30).
    Run on the ideal clarifier; test_bsm1_takacs_dry_weather_runs is the
    layered settler's counterpart."""
    plant = build_bsm1(model=asm1, use_takacs=False)
    plant.add_influent("feed", load_bsm1_influent("dry", asm1), to="inlet_mix.fresh")
    sol = _run(plant, t_end=14.0, n_save=8)
    assert jnp.all(jnp.isfinite(sol.state))
    # Healthy plant under the diurnal load: biomass sustained, nitrified.
    assert float(sol.C_named("tank5", "XB_H")[-1]) > 1000.0
    assert float(sol.C_named("tank5", "SNH")[-1]) < 5.0
    assert float(sol.C_named("tank5", "SNO")[-1]) > 1.0


@pytest.mark.slow
def test_bsm1_takacs_dry_weather_runs(asm1):
    """The full Takács 1-D clarifier plant also integrates the dynamic dry
    influent to a healthy state (issue #30): the fixed-setpoint recycle pumps
    keep the layered settler's flows bounded under diurnal forcing."""
    plant = build_bsm1(model=asm1, use_takacs=True)
    plant.add_influent("feed", load_bsm1_influent("dry", asm1), to="inlet_mix.fresh")
    sol = plant.solve(
        t_span=(0.0, 14.0), t_eval=jnp.linspace(0.0, 14.0, 8),
        rtol=1e-4, atol=1e-3,
        integrator=aquakin.IntegratorConfig(max_steps=200_000),
    )
    assert jnp.all(jnp.isfinite(sol.state))
    assert float(sol.C_named("tank5", "XB_H")[-1]) > 1000.0
    assert float(sol.C_named("tank5", "SNH")[-1]) < 5.0


@pytest.mark.slow
def test_metrics_compute_finite(asm1, bsm1_plant, sol_10d):
    """The metrics module produces finite values on a BSM1 trajectory."""
    plant, sol = bsm1_plant, sol_10d

    # Effluent = the clarifier overflow, reconstructed from the saved states.
    eff = plant.stream(sol, "clarifier.overflow")
    averages = effluent_averages(eff.t, eff.C, eff.Q, asm1)
    for key, val in averages.items():
        assert val >= 0.0, f"{key} is negative: {val}"
        assert val < 1e4, f"{key} unreasonably large: {val}"

    # TSS conversion.
    tss = derived_TSS(sol.state[-1, :asm1.n_species], asm1)
    assert float(tss) > 0.0


@pytest.mark.slow
def test_metrics_accept_stream_series(asm1, bsm1_plant, sol_10d):
    """The metric kernels take a StreamSeries directly (model from the stream),
    giving the same result as the unpacked-array call."""
    plant, sol = bsm1_plant, sol_10d
    eff = plant.stream(sol, "clarifier.overflow")

    # StreamSeries form == explicit-array form.
    eqi_stream = effluent_quality_index(eff)
    eqi_arrays = effluent_quality_index(eff.t, eff.C, eff.Q, asm1)
    assert eqi_stream == pytest.approx(eqi_arrays)

    avg_stream = effluent_averages(eff)
    avg_arrays = effluent_averages(eff.t, eff.C, eff.Q, asm1)
    assert avg_stream == pytest.approx(avg_arrays)

    # derived_* take a StreamSeries (model from it) and match the array form.
    tss_stream = derived_TSS(eff)
    tss_arrays = derived_TSS(eff.C, asm1)
    assert jnp.allclose(tss_stream, tss_arrays)


@pytest.mark.slow
def test_evaluate_bsm1_indices(asm1, constant_influent):
    """evaluate_bsm1 returns finite, positive EQI / OCI and component terms."""
    plant = build_bsm1(model=asm1)
    plant.add_influent("feed", constant_influent, to="inlet_mix.fresh")
    # Settle toward steady state so the indices are representative.
    sol = plant.solve(
        t_span=(0.0, 60.0), t_eval=jnp.linspace(50.0, 60.0, 6),
        rtol=1e-4, atol=1e-3,
        integrator=aquakin.IntegratorConfig(max_steps=200_000),
    )
    ev = evaluate_bsm1(plant, sol)
    assert isinstance(ev, BSM1Evaluation)
    assert ev.eqi > 0.0 and jnp.isfinite(ev.eqi)
    assert ev.aeration_energy > 0.0
    assert ev.pumping_energy > 0.0
    assert ev.sludge_production > 0.0
    # The two unaerated reactors (tanks 1-2) are mechanically mixed.
    assert ev.mixing_energy > 0.0
    # OCI is the updated BSM1 form AE + PE + ME + 5*sludge.
    assert ev.oci == pytest.approx(
        ev.aeration_energy + ev.pumping_energy + ev.mixing_energy
        + 5.0 * ev.sludge_production)
    # The three aerated tanks (tanks 3-5) are counted.
    assert ev.aerated_tanks == ["tank3", "tank4", "tank5"]


def test_evaluate_bsm1_energy_terms_match_the_benchmark_definition(asm1, constant_influent):
    """The fast tier's check of ``evaluate_bsm1`` (the tests above solve for
    weeks and are slow). Open-loop BSM1 runs at fixed flows and kLa, so its
    energy terms do not depend on the state and have the published closed forms
    (Alex et al. 2008), evaluated here on the warm-start state held for a day:

    - aeration ``S_sat · V · sum(kLa) / 1800 = 8 · 1333 · (240 + 240 + 84) / 1800``;
    - pumping ``0.004 Qa + 0.008 Qr + 0.05 Qw`` with ``Qa = 55338``,
      ``Qr = 18446``, ``Qw = 385`` (m³/d);
    - mixing ``0.005 kW/m³ · 24 h`` over the two unaerated 1000 m³ tanks.
    """
    plant = build_bsm1(model=asm1)
    plant.add_influent("feed", constant_influent, to="inlet_mix.fresh")
    y0 = bsm1_warm_start(plant)
    sol = PlantSolution(t=jnp.asarray([0.0, 1.0]), state=jnp.stack([y0, y0]), plant=plant, params=plant.default_parameters())
    ev = evaluate_bsm1(plant, sol, params=plant.default_parameters())
    assert ev.aeration_energy == pytest.approx(8.0 * 1333.0 * (240.0 + 240.0 + 84.0) / 1800.0,
                                               rel=1e-12)
    assert ev.pumping_energy == pytest.approx(0.004 * 55338.0 + 0.008 * 18446.0 + 0.05 * 385.0,
                                              rel=1e-12)
    assert ev.mixing_energy == pytest.approx(0.005 * 2000.0 * 24.0, rel=1e-12)
    assert ev.oci == pytest.approx(
        ev.aeration_energy + ev.pumping_energy + ev.mixing_energy + 5.0 * ev.sludge_production,
        rel=1e-12,
    )
    assert ev.aerated_tanks == ["tank3", "tank4", "tank5"]


@pytest.mark.slow
def test_run_to_steady_state_default_reaches_the_bsm1_steady_state(bsm1_plant):
    """With no options, run_to_steady_state on BSM1 lands on the steady state
    steady_state() finds, whose effluent SNH is the published open-loop
    1.733 g N/m3. The norm test that used to be the default stopped at day 36
    with the tanks' particulates still relaxing (time constant ~9 d), and the
    effluent SNH at 1.82, 5% high (issue #1370). The 1e-4 relative bound is the
    distance a scaled residual of 1e-6 allows for that time constant, with room."""
    ss = bsm1_plant.run_to_steady_state()
    root = bsm1_plant.steady_state()
    assert ss.converged and ss.residual <= 1e-6 and root.converged
    # Every state within 1e-4 of the root, relative to its size (floored at a
    # millionth of the largest, as the steady-state scaling floors it).
    a, b = jnp.abs(root.state), jnp.abs(ss.state - root.state)
    assert float(jnp.max(b / jnp.maximum(a, 1e-6 * jnp.max(a)))) < 1e-4
    snh = bsm1_plant.stream(ss.solution, bsm1_plant.effluent_endpoint).C_named("SNH")[-1]
    assert float(snh) == pytest.approx(1.733, abs=5e-4)


def test_a_washout_root_from_a_low_biomass_start_is_not_converged(bsm1_plant):
    """From 1% of the warm start, PTC cuts the nitrifiers to about 1e-19 and
    lands on the washout root, tank-5 ammonia about 40 against the published
    1.733 g N/m3. The nitrifiers were present at the start and grow at that
    root, so it is not a converged steady state (it was reported converged)."""
    with pytest.warns(SteadyStateWarning, match="Washed out during the solve.*XB_A") as said:
        ss = bsm1_plant.steady_state(y0=0.01 * bsm1_warm_start(bsm1_plant), fallback=False)
    assert "SNO" not in str(said[0].message)  # gone too, but only because XB_A is
    assert "Still changing" not in str(said[0].message)  # every rate there is about zero
    tank5 = bsm1_plant.named_state(ss.state)["tank5"]
    assert tank5["XB_A"] < 1e-12
    assert tank5["SNH"] > 30.0
    assert ss.method == "ptc"
    assert not bool(ss.converged)


@pytest.mark.slow
def test_a_low_biomass_start_reaches_the_bsm1_steady_state_by_the_fallback(bsm1_plant):
    """Refused by PTC, the same start goes on to the forward integration,
    which regrows the nitrifiers to the steady state ``steady_state()`` finds
    from the warm start (effluent SNH the published 1.733 g N/m3). The 1e-4
    relative bound is the distance a scaled residual of 1e-6 allows for the
    tanks' ~9 d time constant, with room, as for ``run_to_steady_state``."""
    y0 = bsm1_warm_start(bsm1_plant)
    ss = bsm1_plant.steady_state(y0=0.01 * y0)
    root = bsm1_plant.steady_state(y0=y0)
    assert bool(ss.converged) and bool(root.converged)
    assert ss.method == "ptc->forward"
    a, b = jnp.abs(root.state), jnp.abs(ss.state - root.state)
    assert float(jnp.max(b / jnp.maximum(a, 1e-6 * jnp.max(a)))) < 1e-4
    assert bsm1_plant.named_state(ss.state)["tank5"]["SNH"] == pytest.approx(1.733, abs=5e-4)


@pytest.mark.slow
def test_evaluate_bsm1_on_single_point_steady_state(asm1, constant_influent):
    """The natural 'run to steady state, then evaluate' flow used to crash with
    ZeroDivisionError, because run_to_steady_state returns a one-point solution
    and aeration_energy divided by a zero window. It now returns finite, positive
    indices -- the instantaneous steady-state values (issue #180)."""
    plant = build_bsm1(model=asm1)
    plant.add_influent("feed", constant_influent, to="inlet_mix.fresh")
    ss = plant.run_to_steady_state()
    assert ss.solution.t.shape[0] == 1            # the degenerate single point
    ev = evaluate_bsm1(plant, ss.solution)         # no ZeroDivisionError
    for name in ("eqi", "oci", "aeration_energy", "pumping_energy",
                 "sludge_production"):
        v = getattr(ev, name)
        assert jnp.isfinite(v) and v > 0.0, name
    assert ev.oci == pytest.approx(
        ev.aeration_energy + ev.pumping_energy + ev.mixing_energy
        + 5.0 * ev.sludge_production)
