"""One small problem written in several unit systems, for the tests that no
public calculation depends on the units its input is written in (#1985).

:data:`TWO_STAGE` is a model made to show a units fault: a growth rate corrected
for temperature and saturating in both nutrients, two first-order losses, species in
two currencies (g COD and g N), and every coefficient relating them a parameter
with its unit declared. :data:`T_RUN` is not its reference temperature, and no
value used is a default.

A :class:`UnitSystem` is one way to write the problem: it gives the model, and
writes each number of the problem (a time, a rate, a state, a temperature) in its
units; what it reads back is in days, g/m3 and K, so the answers of two systems
compare number by number. The problem on an hour clock is written two ways, which
exercise different code:

- the same model, with the times a caller gives in hours and ``time_unit="h"``
  (:data:`HOUR_CALL`);
- the model itself written per hour (:func:`~tests.model_variants.with_rates_on_another_clock`),
  the caller giving native times (:data:`HOUR_MODEL`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

from aquakin import SpatialConditions, load_model
from aquakin.schema.loader import shipped_model_data
from tests.model_variants import compiled, with_rates_on_another_clock

TWO_STAGE = {
    "model": {"name": "two_stage", "version": "1.0", "description": "Growth and decay.",
              "references": []},
    "species": [
        {"name": "S", "description": "Substrate", "units": "g_COD/m3",
         "default_concentration": 20.0},
        {"name": "NH", "description": "Ammonia", "units": "g_N/m3",
         "default_concentration": 6.0},
        {"name": "X", "description": "Biomass", "units": "g_COD/m3",
         "default_concentration": 10.0},
    ],
    "conditions": [{"name": "T", "description": "Temperature", "units": "K", "default": 293.15}],
    "reactions": [
        {"name": "growth", "description": "Growth on S and NH",
         "rate": "mu * [S] / (K_S + [S]) * [NH] / (K_N + [NH]) * [X]",
         "parameters": {
             "mu": {"value": 1.5, "units": "1/d", "bounds": [0.05, 20.0],
                    "temperature": {"theta": 1.07, "ref_T": 293.15}},
             "K_S": {"value": 8.0, "units": "g_COD/m3", "bounds": [0.5, 100.0]},
             "K_N": {"value": 1.5, "units": "g_N/m3", "bounds": [0.05, 20.0]},
             "Y": {"value": 0.6, "units": "g_COD/g_COD"},
             "i_N": {"value": 0.08, "units": "g_N/g_COD"}},
         "stoichiometry": {"S": "-1 / Y", "NH": "-i_N", "X": 1}},
        {"name": "decay", "description": "Decay of X",
         "rate": "b * [X]",
         "parameters": {
             "b": {"value": 0.3, "units": "1/d", "bounds": [0.01, 5.0]},
             "i_NX": {"value": 0.05, "units": "g_N/g_COD"}},
         "stoichiometry": {"X": -1, "NH": "i_NX"}},
        # Never fitted, so a fit made with it misread cannot make up for it.
        {"name": "loss", "description": "Loss of ammonia",
         "rate": "k_loss * [NH]",
         "parameters": {"k_loss": {"value": 0.25, "units": "1/d", "bounds": [0.01, 5.0]}},
         "stoichiometry": {"NH": -1}},
    ],
}

#: The free parameters of the fits, and their values per day in the runs.
FREE = ["growth.mu", "decay.b"]
TRUE = (2.0, 0.4)
#: The temperature of every run: off the reference one, so a rate read at the
#: wrong one differs (K).
T_RUN = 285.15
#: The start of every run (g/m3), off the model's default concentrations.
START = (30.0, 5.0, 12.0)
#: The sample times of a run, in days.
DAYS = np.array([0.1, 0.25, 0.5, 1.0, 1.5])


@dataclass(frozen=True)
class UnitSystem:
    """One way to write the problem.

    Attributes
    ----------
    name : str
    call_unit : str or None
        The ``time_unit=`` a call is given; ``None`` for a native one.
    model_unit : str
        The time unit the model's rates are written in.
    plant_unit : str or None
        The clock of a plant on the model; ``None`` for the model's own.
    """

    name: str
    call_unit: str | None = None
    model_unit: str = "d"
    plant_unit: str | None = None

    @property
    def written(self) -> UnitSystem:
        """This system without its call's unit: what a reactor or plant is built
        in, so systems that differ only in the call share one."""
        return UnitSystem("written", model_unit=self.model_unit, plant_unit=self.clock)

    # --- the model ---

    @property
    def model(self):
        return _model_on(self.model_unit)

    @property
    def model_data(self) -> dict:
        """The model's file, as data."""
        return _data_on(self.model_unit)

    @property
    def asm1(self):
        """The shipped ASM1, written in this system."""
        return _asm1_on(self.model_unit)

    @property
    def conditions(self):
        return SpatialConditions.uniform(1, T=T_RUN)

    def params(self, mu=TRUE[0], b=TRUE[1]):
        """The parameter vector at ``mu`` and ``b`` given per day."""
        return self.model.parameter_values(dict(zip(FREE, (self.rate(mu), self.rate(b)), strict=True)))

    # --- time ---

    @property
    def native_per_day(self) -> float:
        """Units of the model's own time in a day."""
        return _PER_DAY[self.model_unit]

    @property
    def per_day(self) -> float:
        """Units of the time a call is given in, in a day."""
        return _PER_DAY[self.call_unit or self.model_unit]

    @property
    def in_unit(self) -> dict:
        """The ``time_unit`` argument of a call that takes one."""
        return {} if self.call_unit is None else {"time_unit": self.call_unit}

    def times(self, days) -> np.ndarray:
        """``days`` as a call with :attr:`in_unit` takes them."""
        return np.asarray(days, dtype=float) * self.per_day

    def native(self, days):
        """``days`` in the model's own time unit, for a call that takes no unit."""
        return np.asarray(days, dtype=float) * self.native_per_day

    def rate(self, per_day):
        """A number per day (a rate, a velocity) in the model's time unit."""
        return per_day / self.native_per_day

    def per_day_of(self, native):
        """A number per the model's time unit, per day."""
        return np.asarray(native) * self.native_per_day


    # --- a plant's clock ---

    @property
    def clock(self) -> str:
        return self.plant_unit or self.model_unit

    @property
    def plant_per_day(self) -> float:
        """Units of the plant's own time in a day."""
        return _PER_DAY[self.clock]

    def plant_times(self, days) -> np.ndarray:
        """``days`` as a plant's call with :attr:`in_unit` takes them."""
        return np.asarray(days, dtype=float) * _PER_DAY[self.call_unit or self.clock]

    def plant_native(self, days):
        """``days`` on the plant's own clock."""
        return np.asarray(days, dtype=float) * self.plant_per_day

    def plant_rate(self, per_day):
        """A unit setting per day (a flow, a kLa) on the plant's clock."""
        return per_day / self.plant_per_day


_PER_DAY = {"d": 1.0, "h": 24.0}

#: The problem as written above.
DAY = UnitSystem("day")
#: Times given in hours, with ``time_unit="h"``, to the model per day.
HOUR_CALL = UnitSystem("hour_call", call_unit="h")
#: The model written per hour, given native times.
HOUR_MODEL = UnitSystem("hour_model", model_unit="h")
#: The model per day in a plant on an hour clock.
HOUR_PLANT = UnitSystem("hour_plant", plant_unit="h")


def _data_on(unit: str) -> dict:
    return TWO_STAGE if unit == "d" else with_rates_on_another_clock(TWO_STAGE, unit)


@cache
def _model_on(unit: str):
    return compiled(_data_on(unit))


@cache
def _asm1_on(unit: str):
    if unit == "d":
        return load_model("asm1")
    return compiled(with_rates_on_another_clock(shipped_model_data("asm1"), unit))
