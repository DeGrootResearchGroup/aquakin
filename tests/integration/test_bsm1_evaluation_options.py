"""The BSM1 evaluation's own arithmetic and the options it passes on.

``test_bsm_evaluation_wiring.py`` checks its default figures on the held BSM1
plant; here are the totals and the report built from them, and the settings a
caller gives, each compared with a hand calculation on the same plant.
"""

import jax.numpy as jnp
import pytest

from aquakin.plant import AerationSystem
from aquakin.plant.bsm import BSM1Evaluation, evaluate_bsm1
from aquakin.plant.bsm.bsm1 import BSM1_KLA, BSM1_TANK_VOLUMES
from aquakin.plant.bsm.evaluation import _bypass_bod_correction

VOLUME_KLA = sum(v * k for v, k in zip(BSM1_TANK_VOLUMES, BSM1_KLA, strict=True))


def test_the_saturation_given_sets_the_aeration_energy(held_bsm1):
    """``S_sat / 1800 * sum(V kLa)`` at the saturation asked for, and the OCI
    with it."""
    plant, sol, default = held_bsm1
    ev = evaluate_bsm1(plant, sol, do_saturation=9.0)
    assert ev.aeration_energy == pytest.approx(9.0 / 1800.0 * VOLUME_KLA, rel=1e-12)
    assert ev.oci - default.oci == pytest.approx(1.0 / 1800.0 * VOLUME_KLA, rel=1e-9)
    assert ev.effluent == default.effluent and ev.effluent["SNH"] > 0.0


def test_a_blower_design_gives_the_air_and_replaces_the_correlation(held_bsm1):
    """Air: ``kLa 9.09 V / 1000`` kg O2/d over 24 % transfer of 0.279 kg/m3."""
    plant, sol, default = held_bsm1
    assert default.air_flow is None
    ev = evaluate_bsm1(plant, sol, aeration_system=AerationSystem(depth=4.0))
    air = VOLUME_KLA * 9.09 / 1000.0 / (0.24 * 0.279)
    assert ev.air_flow == pytest.approx(air, rel=1e-12)
    ratio = (101.325 + 9.80665 * 4.0) / 101.325
    power = air / 86400.0 * 101.325 / 0.6 * 3.5 * (ratio ** (0.4 / 1.4) - 1.0)
    assert ev.aeration_energy == pytest.approx(24.0 * power, rel=1e-12)


def test_the_streams_given_are_the_ones_scored(held_bsm1):
    """Scoring the underflow in the overflow's place gives the sludge's solids."""
    plant, sol, default = held_bsm1
    ev = evaluate_bsm1(plant, sol, effluent_port="underflow_split.waste")
    assert ev.effluent["TSS"] > 100.0 * default.effluent["TSS"]
    # The wastage at its concentration is the sludge production, kg/d.
    waste = plant.stream(sol, "underflow_split.waste")
    assert ev.sludge_production == pytest.approx(ev.effluent["TSS"] * float(waste.Q[0]) * 1e-3, rel=1e-9)


def test_the_electricity_and_the_report_add_up():
    """1000 + 200 + 40 kWh/d; the report's sludge line carries five times its
    300 kg/d, so its contributions add up to the OCI."""
    ev = BSM1Evaluation(eqi=6000.0, oci=2740.0, aeration_energy=1000.0, pumping_energy=200.0,
                        mixing_energy=40.0, sludge_production=300.0)
    assert ev.total_energy() == 1240.0
    assert ev.kpis()["Energy (kWh/d)"] == 1240.0
    rows = {line[2:20].strip(): line.split() for line in ev.report().splitlines() if "/d" in line}
    contributions = [float(rows[label][-1]) for label in
                     ("Aeration energy  A", "Pumping energy   P", "Mixing energy    M", "Sludge prod.  (x5)")]
    assert contributions == [1000.0, 200.0, 40.0, 1500.0]
    assert sum(contributions) == ev.oci
    unmixed = BSM1Evaluation(eqi=1.0, oci=1.0, aeration_energy=3.0, pumping_energy=2.0, sludge_production=1.0)
    assert unmixed.total_energy() == 5.0


def test_bypassed_sewage_is_scored_at_its_own_bod_factor(asm1):
    """Treated flow of 100 to 300 m3/d at 20 to 60 g/m3 of degradable COD, and
    bypassed flow of 0 to 40 at 200: the BOD averages 0.25 of the one load and
    0.65 of the other over the whole flow, and the EQI, which counted both at
    0.25, gains ``2 x 0.4`` of the bypassed load. An ``f_P`` of 0.2 leaves 0.8
    of the biomass degradable."""
    t = jnp.asarray([0.0, 1.0])
    treated = jnp.stack([asm1.concentrations({"SS": s}, base="zero") for s in (20.0, 60.0)])
    raw = jnp.stack([asm1.concentrations({"SS": 120.0, "XB_H": 100.0}, base="zero")] * 2)
    eqi, bod = _bypass_bod_correction(
        t, 500.0, jnp.asarray([100.0, 300.0]), treated, jnp.asarray([0.0, 40.0]), raw, asm1, 0.2
    )
    treated_load, raw_load = (100 * 20 + 300 * 60) / 2, (0 + 40 * 200) / 2
    assert bod == pytest.approx((0.25 * treated_load + 0.65 * raw_load) / 220.0, rel=1e-12)
    assert eqi == pytest.approx(500.0 + 2 * 0.4 * raw_load * 1e-3, rel=1e-12)
