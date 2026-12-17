"""The energy and N₂O kernels take a volume per tank or a volume history.

A ``(n_tanks,)`` volume is a tank's fixed volume and gives, bit for bit, what the
kernels gave before they took histories (the expressions written out here). A
``(n_t, n_tanks)`` history is a tank whose level varies (an SBR), and each kernel
then integrates ``V(t)`` with the rest of its integrand (closed forms here).
"""

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant.aeration_system import (
    AerationSystem,
    blower_airflow_total,
    blower_energy,
    blower_power_kw,
    required_airflow,
)
from aquakin.plant.ghg import stripped_n2o
from aquakin.plant.metrics import aeration_energy, mixing_energy, time_average

_T = jnp.linspace(0.0, 1.0, 11)
_KLA = jnp.stack([jnp.linspace(0.0, 240.0, 11), jnp.full((11,), 84.0),
                  jnp.where(_T < 0.5, 0.0, 120.0)], axis=1)  # (n_t, 3)
_V = jnp.asarray([1000.0, 1333.0, 777.0])
#: A history whose volumes change over the window.
_V_HIST = _V[None, :] * (1.0 + 0.5 * jnp.sin(3.0 * _T))[:, None]
_SYSTEM = AerationSystem(depth=4.5)
_S = jnp.stack([jnp.linspace(0.1, 0.5, 11)] * 3, axis=1)


def _mean(y):
    return float(np.trapezoid(np.asarray(y), np.asarray(_T)) / 1.0)


def test_fixed_volumes_give_the_kernels_their_previous_numbers_bit_for_bit():
    """Each kernel on a (n_tanks,) volume equals its expression before it took
    histories, with the volume broadcast as ``volumes[None, :]``."""
    assert aeration_energy(_T, _KLA, _V) == float(
        8.0 / (1.8 * 1000.0) * time_average(jnp.sum(_KLA * _V[None, :], axis=1), _T))
    q = required_airflow(_KLA, _V[None, :], _SYSTEM)
    assert blower_airflow_total(_T, _KLA, _V, _SYSTEM) == float(
        time_average(jnp.sum(q, axis=1), _T))
    assert blower_energy(_T, _KLA, _V, _SYSTEM) == float(
        time_average(jnp.sum(blower_power_kw(q, _SYSTEM), axis=1), _T) * 24.0)
    assert stripped_n2o(_T, _KLA, _S, _V) == float(
        time_average(jnp.sum(_KLA * _S * _V[None, :], axis=1) * 1e-3, _T))
    unaerated = (_KLA < 20.0).astype(jnp.float64)
    assert mixing_energy(_T, _KLA, _V, 500.0) == float(
        24.0 * (0.005 * jnp.sum(_V * time_average(unaerated, _T, axis=0)) + 0.005 * 500.0))


def test_a_volume_history_is_integrated_with_the_kla():
    """With V(t): AE = 8/1800 mean(sum kLa V), the air flow and blower power at
    kLa(t) V(t), the stripped N2O mean(sum kLa S V)/1000, and the mixing
    24 (0.005 sum mean(V [kLa < 20]) + 0.005 V_dig)."""
    kla, v = np.asarray(_KLA), np.asarray(_V_HIST)
    assert aeration_energy(_T, _KLA, _V_HIST) == pytest.approx(
        8.0 / 1800.0 * _mean(np.sum(kla * v, axis=1)), rel=1e-12)
    # Clean-water SOTR (kg/d) over the transfer per m3 of air gives the air flow.
    air = kla * _SYSTEM.standard_do_sat * v / 1000.0 / (
        _SYSTEM.effective_sote() * _SYSTEM.o2_per_air)
    assert blower_airflow_total(_T, _KLA, _V_HIST, _SYSTEM) == pytest.approx(
        _mean(np.sum(air, axis=1)), rel=1e-12)
    # The blower power is linear in the air flow.
    kw_per_flow = float(blower_power_kw(1.0, _SYSTEM))
    assert blower_energy(_T, _KLA, _V_HIST, _SYSTEM) == pytest.approx(
        24.0 * kw_per_flow * _mean(np.sum(air, axis=1)), rel=1e-12)
    assert stripped_n2o(_T, _KLA, _S, _V_HIST) == pytest.approx(
        _mean(np.sum(kla * np.asarray(_S) * v, axis=1)) * 1e-3, rel=1e-12)
    assert mixing_energy(_T, _KLA, _V_HIST, 500.0) == pytest.approx(
        24.0 * (0.005 * _mean(np.sum(v * (kla < 20.0), axis=1)) + 0.005 * 500.0), rel=1e-12)
