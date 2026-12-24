"""A published parameter set: the numbers, and what its paper says about them.

These are plain records. :mod:`aquakin.schema.parameter_sets` reads them from
their files and gives a model their values; a loaded model carries the one it
was given as :attr:`~aquakin.core.model.CompiledModel.parameter_set`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

#: What a published set is, and is not, for anyone who lists one.
STARTING_POINT = (
    "A published parameter set is a starting point for calibration. It records what its "
    "authors used for their plant or culture. It does not mean the model has been validated "
    "for that wastewater, or for yours."
)


@dataclass(frozen=True)
class PublishedValue:
    """One constant of a published parameter set.

    Attributes
    ----------
    value : float
        The published number, in the model's units.
    temperature : float or None
        The temperature it holds at (degC); ``None`` when the paper states none.
    theta : float or None
        Its own temperature factor per degree; ``None`` when the paper gives
        none, and the model's is kept.
    source : str
        The paper and table it comes from.
    note : str
        A remark on this number (another value printed elsewhere, a value the
        paper only implies).
    exp : float or None
        The temperature factor as printed, where the paper writes
        ``exp(exp * (T - T0))``; ``theta`` is then its exponential.
    theta_from : str or None
        The set ``theta`` comes from: this one, or the one it builds on where
        the paper changes the number and gives no factor.
    """

    value: float
    temperature: float | None
    theta: float | None
    source: str
    note: str = ""
    exp: float | None = None
    theta_from: str | None = None


@dataclass(frozen=True, repr=False)
class ParameterSet:
    """A published parameter set of a shipped model.

    A set is a starting point for calibration. It records what its authors used
    for their plant or culture, and does not mean the model has been validated
    for that wastewater. ``print`` one to see its values and the temperature
    each holds at.

    Attributes
    ----------
    name : str
        The name :func:`aquakin.load_model` takes as ``parameter_set``.
    model : str
        The shipped model it was written for.
    source : str
        The paper and table.
    wastewater : str
        The wastewater, plant or culture its authors used it for.
    temperature : float or None
        The temperature its values hold at (degC); ``None`` when not stated.
    covers : {"complete", "partial"}
        Whether it gives every parameter of ``model``. The rest of a partial
        set are the model's own defaults.
    values : dict of str to PublishedValue
        The constants by parameter name, those of the set it builds on included.
    based_on : str or None
        The set it changes some values of.
    other_rate_law : dict of str to str
        The constants fitted with a rate law other than the model's, and how it
        differs.
    notes : tuple of str
        Remarks on the whole set.
    cautions : tuple of str
        On a loaded model's set, what loading it warned about.
    """

    name: str
    model: str
    source: str
    wastewater: str
    temperature: float | None
    covers: Literal["complete", "partial"]
    values: dict[str, PublishedValue]
    based_on: str | None = None
    other_rate_law: dict[str, str] | None = None
    notes: tuple[str, ...] = ()
    cautions: tuple[str, ...] = ()

    def __repr__(self) -> str:
        return (
            f"ParameterSet({self.name!r}, model={self.model!r}, {self.covers}, "
            f"{at_temperature(self.temperature)}, {self.source!r})"
        )

    def __str__(self) -> str:
        lines = [
            f"{self.name}: a {self.covers} parameter set for {self.model}",
            f"  Source: {self.source}",
            f"  Wastewater: {self.wastewater}",
        ]
        if self.based_on is not None:
            lines.append(f"  Based on: {self.based_on}")
        lines += [f"  Note: {n}" for n in self.notes]
        lines.append("  Values:")
        for name, v in self.values.items():
            theta = "" if v.theta is None else f", theta={v.theta:g}{self.theta_origin(v)}"
            note = f"  ({v.note})" if v.note else ""
            lines.append(f"    {name} = {v.value:g} {at_temperature(v.temperature)}{theta}{note}")
        lines.append(
            "  Where no theta is shown the paper gives no temperature factor: the model's "
            "is used, if it has one."
        )
        for name, why in (self.other_rate_law or {}).items():
            lines.append(f"  Another rate law: {name}: {why}")
        lines.append(f"  {STARTING_POINT}")
        return "\n".join(lines)

    def theta_origin(self, value: PublishedValue) -> str:
        """``" from <set>"`` for a temperature factor that is not this set's own."""
        return "" if value.theta_from in (None, self.name) else f" from {value.theta_from}"


def at_temperature(celsius: float | None) -> str:
    """``"at 15 degC"``, or that no temperature is stated."""
    return "at an unstated temperature" if celsius is None else f"at {celsius:g} degC"
