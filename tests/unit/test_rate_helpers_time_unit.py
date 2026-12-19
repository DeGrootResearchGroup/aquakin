"""The energy, dosing and blower helpers take their rates per day, or per the
``time_unit=`` they are given: a kLa in 1/h or a flow in m3/h gives the same
result as the same rate written per day."""

import jax.numpy as jnp
import pytest

from aquakin.plant._constants import per_day
from aquakin.plant.aeration_system import (
    AerationSystem,
    blower_airflow_total,
    blower_energy,
    design_summary,
    required_airflow,
)
from aquakin.plant.metrics import (
    aeration_energy,
    carbon_mass,
    heating_energy,
    pumping_energy,
    pumping_energy_bsm2,
)

T = jnp.asarray([0.0, 0.5, 1.0])
KLA_D = jnp.asarray([[120.0, 84.0], [150.0, 90.0], [130.0, 60.0]])  # 1/d
Q_D = jnp.asarray([18446.0, 20000.0, 19000.0])  # m3/d
VOLUMES = jnp.asarray([1333.0, 1333.0])
SYSTEM = AerationSystem(depth=4.5)


def _per(rate, divisor):
    """``rate`` per day written per a unit that many times shorter."""
    return rate / divisor


# (name, the result from per-day rates, the result from per-hour rates)
CASES = [
    (
        "aeration_energy",
        lambda: aeration_energy(T, KLA_D, VOLUMES),
        lambda: aeration_energy(T, _per(KLA_D, 24.0), VOLUMES, time_unit="h"),
    ),
    (
        "pumping_energy",
        lambda: pumping_energy(T, Q_D, 0.5 * Q_D, 0.02 * Q_D),
        lambda: pumping_energy(
            T, _per(Q_D, 24.0), _per(0.5 * Q_D, 24.0), _per(0.02 * Q_D, 24.0), time_unit="h"
        ),
    ),
    (
        "pumping_energy_bsm2",
        lambda: pumping_energy_bsm2(T, {"internal": Q_D, "ras": 0.5 * Q_D}),
        lambda: pumping_energy_bsm2(
            T, {"internal": _per(Q_D, 24.0), "ras": _per(0.5 * Q_D, 24.0)}, time_unit="h"
        ),
    ),
    (
        "carbon_mass",
        lambda: carbon_mass(T, jnp.asarray([2.0, 2.5, 3.0]), 400_000.0),
        lambda: carbon_mass(T, _per(jnp.asarray([2.0, 2.5, 3.0]), 24.0), 400_000.0, time_unit="h"),
    ),
    (
        "heating_energy",
        lambda: heating_energy(T, 0.01 * Q_D, 15.0),
        lambda: heating_energy(T, _per(0.01 * Q_D, 24.0), 15.0, time_unit="h"),
    ),
    (
        "blower_airflow_total",
        lambda: blower_airflow_total(T, KLA_D, VOLUMES, SYSTEM),
        lambda: blower_airflow_total(T, _per(KLA_D, 24.0), VOLUMES, SYSTEM, time_unit="h"),
    ),
    (
        "blower_energy",
        lambda: blower_energy(T, KLA_D, VOLUMES, SYSTEM),
        lambda: blower_energy(T, _per(KLA_D, 24.0), VOLUMES, SYSTEM, time_unit="h"),
    ),
    (
        "required_airflow",
        lambda: float(required_airflow(120.0, 1333.0, SYSTEM)),
        lambda: float(required_airflow(5.0, 1333.0, SYSTEM, time_unit="h")),
    ),
]


@pytest.mark.parametrize(("name", "per_day_result", "per_hour_result"), CASES, ids=[c[0] for c in CASES])
def test_a_rate_per_hour_gives_the_per_day_result(name, per_day_result, per_hour_result):
    expected = per_day_result()
    assert expected > 0.0
    assert per_hour_result() == pytest.approx(expected, rel=1e-12)


def test_design_summary_reports_the_kla_per_day():
    """A design point at kLa 5 1/h is the one at 120 1/d, and reports 120."""
    hourly = design_summary(5.0, 1333.0, SYSTEM, time_unit="h")
    daily = design_summary(120.0, 1333.0, SYSTEM)
    assert hourly.kla == pytest.approx(120.0, rel=1e-12)
    assert hourly.airflow == pytest.approx(daily.airflow, rel=1e-12)
    assert hourly.power == pytest.approx(daily.power, rel=1e-12)
    assert hourly.sotr == pytest.approx(daily.sotr, rel=1e-12)


def test_per_day_leaves_a_daily_rate_alone_and_refuses_a_non_time():
    rate = jnp.asarray([1.0, 2.0])
    assert per_day(rate, None) is rate
    assert per_day(rate, "d") is rate
    assert per_day(2.0, "min") == pytest.approx(2880.0, rel=1e-12)
    for not_time in ("parsec", "m"):
        with pytest.raises(ValueError, match=f"time_unit '{not_time}' is not a unit of time"):
            per_day(1.0, not_time)


def test_eqi_per_hour_equals_per_day(asm1):
    from aquakin.plant.metrics import effluent_quality_index

    C = jnp.tile(asm1.concentrations({"SS": 5.0, "XS": 20.0, "SNH": 2.0, "SNO": 8.0}), (3, 1))
    daily = effluent_quality_index(T, C, Q_D, asm1)
    assert daily > 0.0
    hourly = effluent_quality_index(T, C, _per(Q_D, 24.0), asm1, time_unit="h")
    assert hourly == pytest.approx(daily, rel=1e-12)
    with pytest.raises(ValueError, match="'m' is not a unit of time"):
        effluent_quality_index(T, C, Q_D, asm1, time_unit="m")
