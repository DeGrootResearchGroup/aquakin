"""Disinfection unit ops: UV dose-response and chlorine CT / log-removal (#280).

The UV reactor and the chlorine contact tank pass the process stream through and
reduce the indicator-organism density carried on the stream (``scalars["org"]``,
else a design ``inlet_density``). These checks pin the credit physics against its
closed form, the units' pass-through + log-removal, the indicator transport
through the flowsheet, and AD-cleanliness.
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin import (
    ChlorineContactUnit,
    UVUnit,
    ct_log_removal,
    ct_value,
    t10_from_baffling,
    t10_from_rtd,
    uv_dose,
    uv_log_inactivation,
)
from aquakin.plant.cstr import CSTRUnit
from aquakin.plant.disinfection import uvt_intensity_factor
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.mixer import MixerUnit, ThresholdSplitter
from aquakin.plant.plant import Plant
from aquakin.plant.streams import Stream, mixed_scalars

# --- credit physics ---------------------------------------------------------

def test_uv_dose_and_log_inactivation():
    # dose = intensity * exposure; log = dose / d10
    assert float(uv_dose(3.5, 8.64)) == pytest.approx(30.24, rel=1e-9)
    assert float(uv_log_inactivation(30.24, 6.0)) == pytest.approx(5.04, rel=1e-9)
    # UVT correction scales the intensity linearly
    assert float(uv_dose(3.5, 8.64, uvt=65.0, uvt_ref=98.0)) == pytest.approx(
        30.24 * 65.0 / 98.0, rel=1e-9)
    # tailing cap
    assert float(uv_log_inactivation(1000.0, 6.0, max_log=4.0)) == pytest.approx(4.0)


def test_uvt_intensity_factor_is_the_transmittance_ratio():
    """The first-order correction is ``uvt / uvt_ref``, elementwise, and exactly
    1 when either transmittance is missing."""
    assert float(uvt_intensity_factor(65.0, 98.0)) == pytest.approx(65.0 / 98.0, rel=1e-15)
    np.testing.assert_allclose(
        np.asarray(uvt_intensity_factor(jnp.array([70.0, 98.0]), 98.0)),
        [70.0 / 98.0, 1.0],
        rtol=1e-15,
    )
    assert uvt_intensity_factor(None, 98.0) == 1.0
    assert uvt_intensity_factor(65.0, None) == 1.0


def test_chlorine_ct_and_log_removal():
    # T10 = baffling * V/Q ; CT = residual * T10
    t10 = float(t10_from_baffling(500.0, 1000.0, 0.5))
    assert t10 == pytest.approx(0.25, rel=1e-9)               # 0.5 * 500/1000
    assert float(ct_value(2.0, t10)) == pytest.approx(0.5, rel=1e-9)
    assert float(ct_log_removal(0.5, 0.05)) == pytest.approx(10.0, rel=1e-9)
    assert float(ct_log_removal(100.0, 0.05, max_log=4.0)) == pytest.approx(4.0)


def test_t10_from_rtd_uses_percentile():
    """The non-ideal-contactor T10 is the 10th percentile of the RTD F-curve."""
    from aquakin.utils.rtd import percentile_time
    t = jnp.linspace(0.0, 2.0, 201)
    # a simple CSTR-like pulse response E(t) = exp(-t/tau)/tau
    C = jnp.exp(-t / 0.5)
    assert float(t10_from_rtd(t, C)) == pytest.approx(
        float(percentile_time(t, C, 0.10)), rel=1e-9)


# --- indicator on the stream ------------------------------------------------

def test_stream_org_roundtrip_and_mixing(asm1):
    C = asm1.default_concentrations()
    s = Stream(Q=jnp.asarray(10.0), C=C, model=asm1)
    assert s.scalars.get("org") is None
    assert float(replace(s, scalars={**s.scalars, "org": jnp.asarray(5.0)}).scalars["org"]) == 5.0
    assert s.with_C(C).scalars.get("org") is None             # preserved (was absent)
    # flow-weighted mix of two indicator-carrying inlets
    a = Stream(Q=jnp.asarray(10.0), C=C, model=asm1, scalars={"org": jnp.asarray(100.0)})
    b = Stream(Q=jnp.asarray(30.0), C=C, model=asm1, scalars={"org": jnp.asarray(200.0)})
    org = mixed_scalars({"a": a, "b": b}, ["a", "b"]).get("org")
    assert float(org) == pytest.approx((10 * 100 + 30 * 200) / 40)
    # an org-agnostic inlet is ignored, not allowed to poison the mix
    n = Stream(Q=jnp.asarray(5.0), C=C, model=asm1)
    assert float(mixed_scalars({"a": a, "n": n}, ["a", "n"])["org"]) == pytest.approx(100.0)
    # fully agnostic -> the scalar is omitted from the map entirely
    assert "org" not in mixed_scalars({"n": n}, ["n"])


# --- UV unit ----------------------------------------------------------------

def test_uv_unit_reduces_indicator_and_passes_process_through(asm1):
    uv = UVUnit("uv", asm1, volume=0.1, intensity=3.5, d10=6.0, inlet_density=1e6)
    C = asm1.default_concentrations()
    flow = jnp.asarray(1000.0)
    s_in = Stream(Q=flow, C=C, model=asm1,
                  scalars={"T": jnp.asarray(293.0), "org": jnp.asarray(1e6)})
    out = uv.compute_outputs(0.0, uv.initial_state(), {"in": s_in},
                             asm1.default_parameters())["out"]
    log = float(uv.log_inactivation(flow))
    assert float(out.scalars["org"]) == pytest.approx(1e6 * 10 ** (-log), rel=1e-9)
    assert bool(jnp.allclose(out.C, C))                       # process stream unchanged
    assert float(out.Q) == 1000.0 and float(out.scalars["T"]) == 293.0  # Q / T pass through
    assert uv.state_size == 0
    # falls back to inlet_density when the inlet carries no indicator
    out2 = uv.compute_outputs(0.0, uv.initial_state(),
                              {"in": Stream(Q=flow, C=C, model=asm1)},
                              asm1.default_parameters())["out"]
    assert float(out2.scalars["org"]) == pytest.approx(1e6 * 10 ** (-log), rel=1e-9)


# --- chlorine contact unit --------------------------------------------------

def test_chlorine_residual_dynamics_and_validation(asm1):
    cl = ChlorineContactUnit("cl", asm1, volume=500.0, dose=5.0, ct_per_log=0.05,
                             decay_rate=2.0, baffling_factor=0.5)
    C = asm1.default_concentrations()
    s_in = Stream(Q=jnp.asarray(1000.0), C=C, model=asm1)
    # dCl/dt = (Q/V)(dose - Cl) - k*Cl  ; at Cl=2: (1000/500)(5-2) - 2*2 = 2
    d = cl.rhs(0.0, jnp.asarray([2.0]), {"in": s_in}, asm1.default_parameters())
    assert float(d[0]) == pytest.approx((1000.0 / 500.0) * (5.0 - 2.0) - 2.0 * 2.0)
    assert cl.state_size == 1
    with pytest.raises(ValueError, match="volume must be a positive number"):
        ChlorineContactUnit("c", asm1, volume=0.0, dose=5.0, ct_per_log=1.0)
    with pytest.raises(ValueError, match="ct_per_log must be > 0"):
        ChlorineContactUnit("c", asm1, volume=1.0, dose=5.0, ct_per_log=0.0)


def test_chlorine_dechlorination_zeros_discharged_residual(asm1):
    cl = ChlorineContactUnit("cl", asm1, volume=500.0, dose=5.0, ct_per_log=1.0,
                             dechlorinate=True)
    assert cl.discharged_residual(jnp.asarray([2.0])) == 0.0
    cl2 = ChlorineContactUnit("cl", asm1, volume=500.0, dose=5.0, ct_per_log=1.0)
    assert cl2.discharged_residual(jnp.asarray([2.0])) == pytest.approx(2.0)


# --- plant integration ------------------------------------------------------

def test_disinfection_train_in_a_plant(asm1):
    """A chlorine + UV train reduces the indicator through the flowsheet, the
    chlorine residual reaches its steady state, and the effluent indicator is
    surfaced on the reconstructed stream."""
    p = Plant("disinfect", time_unit="d")
    p.add_unit(ChlorineContactUnit("cl", asm1, volume=500.0, dose=5.0,
                                   ct_per_log=0.05, decay_rate=2.0,
                                   baffling_factor=0.5, inlet_density=1e6))
    p.add_unit(UVUnit("uv", asm1, volume=0.2, intensity=3.5, d10=6.0))
    p.add_influent("feed", InfluentSeries.constant(asm1, SS=60.0, SNH=20.0, Q=1000.0),
                   to="cl.in")
    p.connect("cl.out", "uv.in")
    sol = p.solve(t_span=(0.0, 2.0), t_eval=jnp.linspace(0.0, 2.0, 11))
    assert np.all(np.isfinite(np.asarray(sol.state)))
    # chlorine residual -> steady state dose/(1 + k*HRT) = 5/(1 + 2*0.5) = 2.5
    res = np.asarray(sol.unit_state("cl"))[:, 0]
    assert res[-1] == pytest.approx(2.5, abs=0.05)
    # effluent indicator is surfaced and monotonically reduced along the train
    cl_out = p.stream(sol, "cl.out")
    uv_out = p.stream(sol, "uv.out")
    assert cl_out.org is not None and uv_out.org is not None
    assert float(cl_out.org[-1]) < 1e6                        # chlorine reduced it
    assert float(uv_out.org[-1]) < float(cl_out.org[-1])      # UV reduced it further


def test_grad_through_disinfection_plant(asm1):
    """The gradient through a chlorine-contact plant solve has a closed form.

    The residual obeys ``dCl/dt = (Q/V)(dose - Cl) - k Cl``, i.e. it relaxes at
    ``lam = Q/V + k = 4 /d`` to ``Cl_ss = (Q/V) dose / lam = 2.5``, so
    ``Cl(1) = Cl_ss + (Cl0 - Cl_ss) exp(-lam)`` and the loss ``Cl(1)**2`` has
    ``dL/dCl0 = 2 Cl(1) exp(-lam)``. The train has no reactive unit, so of
    the parameters only the dose (the plant parameter ``"cl.dose"``) enters it,
    through ``Cl(1)`` in proportion: the gradient in a scale ``s`` on every
    parameter is ``dose * dL/d(dose) = 2 Cl(1)**2``.
    """
    p = Plant("disinfect", time_unit="d")
    p.add_unit(ChlorineContactUnit("cl", asm1, volume=500.0, dose=5.0,
                                   ct_per_log=0.5, decay_rate=2.0))
    p.add_influent("feed", InfluentSeries.constant(asm1, SS=60.0, Q=1000.0),
                   to="cl.in")
    base = p.default_parameters()

    def loss(s, y0):
        sol = p.solve(t_span=(0.0, 1.0), t_eval=jnp.array([1.0]), params=base * s, y0=y0)
        return jnp.sum(sol.state ** 2)

    g_s, g_y0 = jax.grad(loss, argnums=(0, 1))(1.0, jnp.zeros(1))
    lam, cl_ss = 1000.0 / 500.0 + 2.0, 2.5
    cl_1 = cl_ss * (1.0 - np.exp(-lam))  # from Cl0 = 0
    assert float(g_s) == pytest.approx(2.0 * cl_1**2, rel=1e-4)
    assert float(g_y0[0]) == pytest.approx(2.0 * cl_1 * np.exp(-lam), rel=1e-4)


def test_grad_through_credit_physics():
    """jax.grad flows through the dose / CT credit (design optimisation)."""
    g_uv = jax.grad(lambda i: uv_log_inactivation(uv_dose(i, 8.64), 6.0))(3.5)
    g_ct = jax.grad(lambda r: ct_log_removal(ct_value(r, 0.25), 0.05))(2.0)
    assert jnp.isfinite(g_uv) and jnp.isfinite(g_ct)
    assert float(g_uv) == pytest.approx(8.64 / 6.0, rel=1e-9)   # d(dose/d10)/di
    assert float(g_ct) == pytest.approx(0.25 / 0.05, rel=1e-9)  # d(CT/ctpl)/dr


@pytest.mark.parametrize(
    ("time_unit", "divisor"), [("d", 1440.0), ("h", 60.0), ("min", None)]
)
def test_ct_per_log_is_reported_in_mg_min_per_l_off_a_minute_clock(asm1, time_unit, divisor):
    """``ct_per_log`` is read on the plant's clock; off minutes ``check_units``
    gives it in the CT tables' mg·min/L and the divisor for a table value.
    Following that advice (a 15 mg·min/L table value divided by it) is then
    reported as 15 mg·min/L; on a plant in minutes nothing is said."""
    def warnings_for(ct_per_log):
        plant = Plant("p", time_unit=time_unit)
        plant.add_unit(
            ChlorineContactUnit("cc", asm1, volume=100.0, dose=5.0, ct_per_log=ct_per_log)
        )
        return [str(w) for w in plant.check_units(include_models=False).warnings]

    if divisor is None:
        assert warnings_for(15.0) == []
        return
    (warning,) = warnings_for(15.0)
    assert f"is read in mg/L x {time_unit} (the plant's clock)" in warning
    assert f"which is {15.0 * divisor:g} mg·min/L" in warning
    assert f"divide a table value by {divisor:g}" in warning
    (warning,) = warnings_for(15.0 / divisor)
    assert "which is 15 mg·min/L" in warning


def test_ct_per_log_says_nothing_without_a_clock(asm1):
    """With no plant time unit there is no clock to read ``ct_per_log`` on, so
    the advisory reports nothing."""
    unit = ChlorineContactUnit("cc", asm1, volume=100.0, dose=5.0, ct_per_log=15.0)
    assert unit.units_advisories(None) == []
    assert len(unit.units_advisories("d")) == 1


def test_a_bypass_counts_when_it_passes_a_uv_unit_of_no_intensity(asm1):
    """The way the user guide gives to count water that goes round a UV unit:
    the organisms per day by hand, 100 m3/d untreated and 900 m3/d less 4 log."""
    plant = Plant("bypass", time_unit="d")
    plant.add_unit(CSTRUnit("tank", asm1, volume=100.0, input_port_names=["in"],
                            conditions={"T": 293.15}))
    plant.add_unit(ThresholdSplitter("capacity", asm1, threshold=900.0,
                                     threshold_port="over", remainder_port="to_uv"))
    plant.add_unit(UVUnit("uv", asm1, volume=1.0, intensity=10.0, d10=5.0, max_log=4.0,
                          inlet_density=1e6))
    plant.add_unit(UVUnit("untreated", asm1, volume=1.0, intensity=0.0, d10=5.0,
                          inlet_density=1e6))
    plant.add_unit(MixerUnit("outfall", ["treated", "bypass"], asm1))
    plant.add_influent("feed", asm1.influent({"SS": 60.0}, Q=1000.0), to="tank.in")
    plant.connect("tank.out", "capacity.in")
    plant.connect("capacity.to_uv", "uv.in")
    plant.connect("capacity.over", "untreated.in")
    plant.connect("uv.out", "outfall.treated")
    plant.connect("untreated.out", "outfall.bypass")
    sol = plant.solve(t_span=(0.0, 1.0), t_eval=jnp.array([0.0, 1.0]))
    outfall = plant.stream(sol, "outfall.out")
    by_hand = (100.0 * 1e6 + 900.0 * 1e6 * 1e-4) / 1000.0
    np.testing.assert_allclose(outfall.Q, 1000.0, rtol=1e-12)
    np.testing.assert_allclose(outfall.org, by_hand, rtol=1e-12)
