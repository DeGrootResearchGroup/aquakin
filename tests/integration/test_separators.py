"""Tests for the BSM2 ideal %TSS separators (thickener / dewatering)."""

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant._constants import ASM1_TSS_FACTOR, ASM1_TSS_SPECIES
from aquakin.plant.clarifier import IdealClarifier
from aquakin.plant.separators import IdealThickener
from aquakin.plant.streams import Stream


def _inlet(asm1, Q, overrides):
    C = asm1.concentrations(overrides)
    return Stream(Q=jnp.asarray(float(Q)), C=C, model=asm1)


def _tss(asm1, C):
    return float(sum(ASM1_TSS_FACTOR * C[asm1.species_index[sp]] for sp in ASM1_TSS_SPECIES))


def _run(unit, s_in):
    out = unit.compute_outputs(jnp.asarray(0.0), jnp.zeros((0,)), {"inlet": s_in},
                               jnp.zeros((0,)))
    return out["underflow"], out["overflow"]


def test_underflow_hits_target_tss(asm1):
    """The underflow is concentrated to exactly target_tss_percent (in mg/L)."""
    unit = IdealThickener(name="thk", model=asm1, target_tss_percent=7.0)
    s_in = _inlet(asm1, 300.0, {"XI": 1000.0, "XS": 0.0, "XB_H": 2000.0,
                                "XB_A": 100.0, "XP": 500.0})
    under, _ = _run(unit, s_in)
    assert _tss(asm1, under.C) == pytest.approx(7.0 * 1e4, rel=1e-6)  # 70000 mg/L


def test_dewatering_target(asm1):
    unit = IdealThickener(name="dw", model=asm1, target_tss_percent=28.0)
    s_in = _inlet(asm1, 100.0, {"XI": 1000.0, "XB_H": 2000.0, "XP": 500.0})
    under, _ = _run(unit, s_in)
    assert _tss(asm1, under.C) == pytest.approx(28.0 * 1e4, rel=1e-6)


def test_flow_and_solids_mass_balance(asm1):
    """Per-species mass conserved; flows sum to the feed; removal fraction of the
    solids reports to the underflow."""
    unit = IdealThickener(name="thk", model=asm1, target_tss_percent=7.0,
                          tss_removal_percent=98.0)
    Q = 300.0
    over = {"XI": 1000.0, "XS": 50.0, "XB_H": 2000.0, "XB_A": 100.0, "XP": 500.0,
            "XND": 5.0, "SS": 30.0, "SNH": 20.0}
    s_in = _inlet(asm1, Q, over)
    under, overflow = _run(unit, s_in)

    # Flow split conserves volume.
    assert float(under.Q + overflow.Q) == pytest.approx(Q, rel=1e-9)

    # Per-species mass balance: Qu*Cu + Qo*Co == Qin*Cin.
    mass_in = Q * s_in.C
    mass_out = float(under.Q) * under.C + float(overflow.Q) * overflow.C
    assert jnp.allclose(mass_out, mass_in, rtol=1e-9, atol=1e-9)

    # Solubles pass through at the inlet concentration in BOTH outlets.
    for sp in ("SI", "SS", "SNH", "SND", "SALK"):
        i = asm1.species_index[sp]
        assert float(under.C[i]) == pytest.approx(float(s_in.C[i]), rel=1e-9)
        assert float(overflow.C[i]) == pytest.approx(float(s_in.C[i]), rel=1e-9)

    # 98% of the settleable solids mass reports to the underflow.
    i_xi = asm1.species_index["XI"]
    frac_under = float(under.Q * under.C[i_xi]) / float(Q * s_in.C[i_xi])
    assert frac_under == pytest.approx(0.98, rel=1e-6)


def test_a_separator_passes_the_feeds_temperature_and_splits_all_of_its_flow(asm1):
    """Both outlets of the thickener and of the ideal clarifier leave at the
    feed's temperature, and the flows each states to the recycle solve add up
    to the feed: 2 % and 98 % for the thickener, the setpoint and the rest for
    the clarifier."""
    feed = Stream(Q=jnp.asarray(300.0), C=asm1.default_concentrations(), model=asm1,
                  scalars={"T": jnp.asarray(284.0)})
    cases = [
        (IdealThickener(name="thk", model=asm1, target_tss_percent=7.0), (6.0, 294.0)),
        (IdealClarifier(name="clar", model=asm1, underflow_Q=100.0), (100.0, 200.0)),
    ]
    for unit, (under, over) in cases:
        out = unit.compute_outputs(jnp.asarray(0.0), jnp.zeros((0,)), {"inlet": feed}, None)
        assert [float(out[p].scalars["T"]) for p in ("underflow", "overflow")] == [284.0, 284.0]
        flows = unit.flow_outputs({"inlet": feed.Q}, None)
        assert float(flows["underflow"]) == pytest.approx(under, rel=1e-12)
        assert float(flows["overflow"]) == pytest.approx(over, rel=1e-12)


def test_overconcentrated_feed_all_to_underflow(asm1):
    """A feed already above the target %TSS cannot be thickened: everything
    leaves with the underflow and the overflow is empty."""
    unit = IdealThickener(name="thk", model=asm1, target_tss_percent=7.0)
    # TSS_in = 0.75 * 100000 = 75000 mg/L > 70000 target.
    s_in = _inlet(asm1, 300.0, {"XI": 100000.0, "XS": 0.0, "XB_H": 0.0,
                                "XB_A": 0.0, "XP": 0.0})
    under, overflow = _run(unit, s_in)
    assert float(overflow.Q) == pytest.approx(0.0, abs=1e-9)
    assert float(under.Q) == pytest.approx(300.0, rel=1e-9)
    assert jnp.allclose(under.C, s_in.C, rtol=1e-9, atol=1e-9)


def test_grad_through_separator(asm1):
    """compute_outputs is differentiable w.r.t. the inlet concentration, and
    the gradient matches a central finite difference along a random direction
    scaled by the state (so zero species stay at zero; step 1e-5 relative, which
    leaves ~4e-8 of truncation from the TSS-dependent flow split)."""
    import jax
    unit = IdealThickener(name="thk", model=asm1, target_tss_percent=7.0)
    C0 = asm1.concentrations(XB_H=2500.0)

    def loss(C):
        s_in = Stream(Q=jnp.asarray(300.0), C=C, model=asm1)
        under, _ = _run(unit, s_in)
        return jnp.sum(under.C)

    g = jax.grad(loss)(C0)
    v = C0 * jnp.asarray(np.random.default_rng(0).uniform(0.5, 1.5, C0.shape))
    h = 1e-5
    fd = (float(loss(C0 + h * v)) - float(loss(C0 - h * v))) / (2.0 * h)
    assert float(g @ v) == pytest.approx(fd, rel=1e-6)


@pytest.mark.parametrize(
    "flows",
    [{"underflow_Q": 18831.0}, {"underflow_Q": 0.0}, {"overflow_Q": 50000.0},
     {"underflow_Q": 50000.0}],
    ids=["normal", "no-underflow", "overflow-above-feed", "underflow-above-feed"],
)
def test_ideal_clarifier_conserves_every_species_when_an_outlet_is_shut(asm1, flows):
    """With an outlet whose flow is zero (set so, or clamped there when the other
    exceeds the feed), the capture fraction sent to it vanished: 99.8 % of the
    solids with the underflow shut. The whole particulate inflow now leaves by
    the outlet that has flow, and every species' mass balances."""
    from aquakin.plant.clarifier import IdealClarifier

    Q = 36892.0
    s_in = _inlet(asm1, Q, {"XI": 2000.0, "XS": 80.0, "XB_H": 4500.0, "XB_A": 270.0,
                            "XP": 800.0, "XND": 6.0, "SS": 1.0, "SNH": 1.5})
    unit = IdealClarifier("cl", asm1, **flows)
    under, overflow = _run(unit, s_in)
    assert float(under.Q + overflow.Q) == pytest.approx(Q, rel=1e-12)
    mass_out = float(under.Q) * np.asarray(under.C) + float(overflow.Q) * np.asarray(overflow.C)
    np.testing.assert_allclose(mass_out, Q * np.asarray(s_in.C), rtol=1e-12, atol=1e-6)
