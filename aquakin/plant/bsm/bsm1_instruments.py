"""BSM1's benchmark sensors and kLa₅ actuator (``build_bsm1_closed_loop(sensors=...)``).

The BSM1 report (Alex et al. 2008, section 7) runs its default closed loop with
realistic instruments rather than ideal ones:

========================  =====  ======================================  ===========
instrument                class  model                                   range
========================  =====  ======================================  ===========
DO sensor, tank 5         A      2 first-order lags, T90 = 1 min         0-10 g/m³
nitrate sensor, tank 2    B0     8 first-order lags, T90 = 10 min        0-20 g N/m³
kLa₅ actuator             --     2 first-order lags, T90 = 4 min         0-360 d⁻¹
========================  =====  ======================================  ===========

Each lag's time constant is ``T90`` divided by the time ``n`` lags of unit time
constant take to reach 90 % of a step, as the benchmark rounds it: 3.89 for two
lags, 11.7724 for eight. A sensor's noise is the benchmark's unit-variance noise
scaled to 2.5 % of its range, added before the range clip.

Each is a :class:`~aquakin.plant.sensor.Sensor`; the actuator lags the DO
controller's command, and tank 5 reads the lagged kLa as ``Aeration(kla_signal=...)``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING

from aquakin.plant._constants import MINUTES_PER_DAY
from aquakin.plant.clock_defaults import day_value, with_clock_defaults
from aquakin.plant.control import PIController
from aquakin.plant.cstr import Aeration
from aquakin.plant.noise import NoiseRecord
from aquakin.plant.sensor import Sensor

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel
    from aquakin.plant.plant import Plant

#: The instrument sets ``build_bsm1_closed_loop`` takes.
SENSOR_SETS = ("ideal", "benchmark")
#: The sensors a noise record can be given for.
NOISY_SENSORS = ("do", "nitrate")
#: A sensor's noise level: this share of its range (BSM1 report, section 7).
BSM1_NOISE_SHARE = 0.025

#: ``T90 / tau`` of ``n`` first-order lags in series, as the benchmark rounds it.
_T90_PER_TAU = {2: 3.89, 8: 11.7724}

#: The signals the benchmark loop's instruments publish.
DO_MEASUREMENT_SIGNAL = "bsm1_SO5_measured"
NITRATE_MEASUREMENT_SIGNAL = "bsm1_SNO2_measured"
KLA5_COMMAND_SIGNAL = "bsm1_kla5_command"
KLA5_SIGNAL = "bsm1_kla5"


@dataclass(frozen=True)
class BenchmarkInstrument:
    """One instrument of the BSM1 report's table: its response and range.

    Attributes
    ----------
    t90 : float
        Time to reach 90 % of a step (d).
    order : int
        The number of first-order lags in series.
    out_min, out_max : float or None
        The range the reading is clipped to (``None`` for the actuator, whose
        range is the aeration's kLa bounds).
    """

    t90: float
    order: int
    out_min: float | None
    out_max: float | None

    @property
    def tau(self) -> float:
        """Each lag's time constant (d)."""
        return self.t90 / _T90_PER_TAU[self.order]


#: Tank 5's DO sensor, class A.
BSM1_DO_SENSOR = BenchmarkInstrument(1.0 / MINUTES_PER_DAY, 2, 0.0, 10.0)
#: Tank 2's nitrate sensor, class B0.
BSM1_NITRATE_SENSOR = BenchmarkInstrument(10.0 / MINUTES_PER_DAY, 8, 0.0, 20.0)
#: The kLa₅ actuator.
BSM1_KLA5_ACTUATOR = BenchmarkInstrument(4.0 / MINUTES_PER_DAY, 2, None, None)


def check_sensor_options(sensors: str, noise: dict | None) -> None:
    """Refuse an instrument set or noise that ``build_bsm1_closed_loop`` cannot use.

    Raises
    ------
    ValueError
        If ``sensors`` is not one of :data:`SENSOR_SETS`, noise is given with
        ideal sensors, or names a sensor other than ``"do"`` and ``"nitrate"``.
    TypeError
        If a noise value is not a :class:`~aquakin.plant.noise.NoiseRecord`.
    """
    if sensors not in SENSOR_SETS:
        raise ValueError(f"sensors must be one of {', '.join(SENSOR_SETS)}; got {sensors!r}.")
    if not noise:
        return
    if sensors == "ideal":
        raise ValueError("noise= needs sensors='benchmark': ideal sensors read without noise.")
    unknown = sorted(set(noise) - set(NOISY_SENSORS))
    if unknown:
        raise ValueError(f"noise= names {unknown}; give it for 'do' and 'nitrate' only.")
    for key, record in noise.items():
        if not isinstance(record, NoiseRecord):
            raise TypeError(f"noise['{key}'] must be a NoiseRecord; got {type(record).__name__}.")


def _scaled(instrument: BenchmarkInstrument, record: NoiseRecord | None) -> NoiseRecord | None:
    """Unit-variance noise at the benchmark's level for ``instrument``."""
    if record is None:
        return None
    assert instrument.out_max is not None and instrument.out_min is not None, "a sensor has a range"
    level = BSM1_NOISE_SHARE * (instrument.out_max - instrument.out_min)
    return dataclasses.replace(record, value=level * record.value)


def benchmark_sensor(
    name: str,
    model: CompiledModel,
    measured: str,
    instrument: BenchmarkInstrument,
    signal_name: str,
    noise: NoiseRecord | None,
) -> Sensor:
    """A sensor of the benchmark's table, its unit-variance ``noise`` scaled to its range."""
    return Sensor(
        name,
        model=model,
        measured=measured,
        signal_name=signal_name,
        tau=instrument.tau,
        order=instrument.order,
        out_min=instrument.out_min,
        out_max=instrument.out_max,
        noise=_scaled(instrument, noise),
    )


def actuated_aeration(aeration: Aeration) -> Aeration:
    """Tank 5's aeration read from the actuator: the closed loop's other settings
    kept, its kLa the actuator's signal, its loop settings back at their defaults
    (the controller is a unit of its own, :func:`add_do_loop`).

    Raises
    ------
    ValueError
        If ``aeration`` is not a closed loop (no ``do_setpoint``).
    """
    if not aeration.is_closed_loop:
        raise ValueError(
            "sensors='benchmark' puts tank 5's DO loop behind a sensor and an actuator, "
            "so its aeration must be a closed loop (do_setpoint=); see bsm1_do_aeration."
        )
    loop_fields = ("do_setpoint", "controller", "sensor", "Kp", "Ti", "Tt")
    loop_fields += ("kla_offset", "kla_min", "kla_max")
    defaults = {f.name: f.default for f in dataclasses.fields(Aeration) if f.name in loop_fields}
    return dataclasses.replace(aeration, **defaults, kla_signal=KLA5_SIGNAL)


def add_do_loop(
    plant: Plant, model: CompiledModel, aeration: Aeration, noise: NoiseRecord | None
) -> None:
    """Add tank 5's DO loop with the benchmark's instruments: the class A sensor,
    the PI controller ``tank5_aeration`` (the closed loop ``aeration`` gave) and
    the kLa₅ actuator, which publishes the kLa tank 5 reads."""
    # On this plant's clock, also when another plant filled its defaults before.
    aeration = with_clock_defaults(aeration, plant.time_unit)
    assert aeration.do_setpoint is not None, "actuated_aeration has checked the loop"
    plant.add_unit(
        benchmark_sensor(
            "do_sensor", model, aeration.species, BSM1_DO_SENSOR, DO_MEASUREMENT_SIGNAL, noise
        )
    )
    plant.connect("tank5", "do_sensor.measured")
    plant.add_unit(
        PIController(
            name="tank5_aeration",
            model=None,
            measured_species=None,
            measured_signal=DO_MEASUREMENT_SIGNAL,
            setpoint=aeration.do_setpoint,
            Kp=day_value(aeration, "Kp"),
            Ti=day_value(aeration, "Ti"),
            Tt=day_value(aeration, "Tt"),
            offset=day_value(aeration, "kla_offset"),
            out_min=aeration.kla_min,
            out_max=day_value(aeration, "kla_max"),
            signal_name=KLA5_COMMAND_SIGNAL,
        )
    )
    plant.add_unit(
        Sensor(
            "kla5_actuator",
            measured_signal=KLA5_COMMAND_SIGNAL,
            signal_name=KLA5_SIGNAL,
            tau=BSM1_KLA5_ACTUATOR.tau,
            order=BSM1_KLA5_ACTUATOR.order,
            out_min=aeration.kla_min,
            out_max=day_value(aeration, "kla_max"),
        )
    )
