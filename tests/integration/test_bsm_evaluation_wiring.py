"""``evaluate_bsm1`` on a solved-looking plant, in the fast tier.

The metric kernels are checked on hand-built arrays (``test_metrics_kernels.py``,
``test_bsm2_oci_and_bypass.py``); what reads them off a plant -- which streams,
which tanks count as aerated, the flows each energy term uses -- is otherwise
reached only by the ``slow`` BSM1 suite. A real solve costs most of a minute to
compile, but the evaluation only reads states: a "solution" that holds the
warm-start state at every time is enough, and makes every time average equal
its instantaneous value, so each index has a closed form from the published
BSM1 definitions (Alex et al. 2008).
"""

import numpy as np
import pytest

from aquakin.plant.bsm.bsm1 import (
    BSM1_DO_SATURATION,
    BSM1_EXTERNAL_RECYCLE_RATIO,
    BSM1_INTERNAL_RECYCLE_RATIO,
    BSM1_KLA,
    BSM1_Q_AVG,
    BSM1_TANK_VOLUMES,
    BSM1_WASTAGE_FLOW,
)


def test_the_bsm1_energy_terms_follow_their_definitions(held_bsm1):
    """Aeration, pumping and mixing energy are the published formulas over the
    builder's tanks and flows: ``AE = S_O,sat / 1800 * sum(V kLa)`` over the
    aerated tanks, ``PE = 0.004 Q_a + 0.008 Q_r + 0.05 Q_w``, and
    ``ME = 24 * 0.005 * V`` over the unaerated ones; and ``OCI = AE + PE + ME +
    5 * sludge``."""
    plant, sol, ev = held_bsm1

    assert ev.aerated_tanks == ["tank3", "tank4", "tank5"]
    ae = (
        BSM1_DO_SATURATION
        / 1800.0
        * sum(v * k for v, k in zip(BSM1_TANK_VOLUMES, BSM1_KLA, strict=True))
    )
    q_a = BSM1_INTERNAL_RECYCLE_RATIO * BSM1_Q_AVG
    q_r = BSM1_EXTERNAL_RECYCLE_RATIO * BSM1_Q_AVG
    pe = 0.004 * q_a + 0.008 * q_r + 0.05 * BSM1_WASTAGE_FLOW
    me = 24.0 * 0.005 * (BSM1_TANK_VOLUMES[0] + BSM1_TANK_VOLUMES[1])
    assert ev.aeration_energy == pytest.approx(ae, rel=1e-12)
    assert ev.pumping_energy == pytest.approx(pe, rel=1e-12)
    assert ev.mixing_energy == pytest.approx(me, rel=1e-12)
    assert ev.sludge_production > 0.0
    assert ev.oci == pytest.approx(ae + pe + me + 5.0 * ev.sludge_production, rel=1e-12)


def test_the_bsm1_eqi_scores_the_clarifier_effluent(held_bsm1):
    """The effluent averages are the clarifier overflow's own concentrations
    (constant in time here), and the EQI weights them as the updated BSM1
    defines: ``Q_e / 1000 * (2 TSS + COD + 2 BOD + 30 TKN + 10 SNO)``."""
    plant, sol, ev = held_bsm1

    effluent = sol.stream("effluent")
    asm1 = plant.units["tank1"].model
    for species in ("SNH", "SNO"):
        expected = float(np.asarray(effluent.C)[0, asm1.species_index[species]])
        assert ev.effluent[species] == pytest.approx(expected, rel=1e-12), species
    q_e = float(np.asarray(effluent.Q)[0])
    e = ev.effluent
    eqi = q_e / 1000.0 * (2 * e["TSS"] + e["COD"] + 2 * e["BOD"] + 30 * e["TKN"] + 10 * e["SNO"])
    assert ev.eqi == pytest.approx(eqi, rel=1e-12)
