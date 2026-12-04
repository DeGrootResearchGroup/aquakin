"""Unit sizes as opt-in plant parameters.

A unit's sizes -- a tank's ``volume``, a settler's ``area`` and ``height``, an
IFAS tank's carrier fill -- are fixed numbers taken when the unit is built.
A unit built with ``size_parameters=True`` makes each of them a plant parameter
``"<unit>.<size>"``, seeded with that number, so a design study can take the
gradient of effluent quality or cost with respect to a size through the same
parameter vector as the operating settings (:mod:`aquakin.plant.flow_setpoint`).
Sizes are opt-in, unlike operating settings, so a plant that does not size its
units keeps the parameter vector it had.

Every place that reads a size reads its live value: :meth:`SizedUnit._size`
inside the unit, and :meth:`SizedUnit.volume_at` for the plant-level readers
(the heat balance, the mass balance, the energy and sludge figures).
"""

from __future__ import annotations

from typing import ClassVar

from aquakin.plant.flow_setpoint import FlowParameterized
from aquakin.plant.units import FixedVolumeUnit, unit_as


class SizedUnit(FlowParameterized):
    """Mixin for a unit whose sizes can be plant parameters.

    A unit lists its sizes in :attr:`size_settings` and declares its own
    ``size_parameters`` constructor field, default ``False`` and marked
    ``metadata={"written_when_set": True}`` so a plant that leaves it off saves
    and fingerprints as it did before the setting existed. With it ``True`` each
    size joins the unit's parameters; reads go
    through :meth:`_size`, which returns the built value when the unit does not
    size itself, so such a unit computes exactly what it did before.
    """

    #: The constructor fields that are sizes, in parameter order.
    size_settings: ClassVar[tuple[str, ...]] = ("volume",)
    #: Whether the sizes are plant parameters (each unit declares the field).
    size_parameters: bool = False

    def _setpoint_values(self) -> dict[str, float | str]:
        """The operating settings and, when they are parameters, the sizes."""
        return {**super()._setpoint_values(), **self._size_values()}

    def _size_values(self) -> dict[str, float | str]:
        """The sizes that are parameters, ``{size: value}`` (none unless
        ``size_parameters``), for a unit that builds its settings itself."""
        if not self.size_parameters:
            return {}
        return {name: float(getattr(self, name)) for name in self.size_settings}

    def _size(self, name: str, params_unit):
        """The live value of size ``name``.

        Parameters
        ----------
        name : str
            One of :attr:`size_settings`.
        params_unit : jnp.ndarray or None
            The unit's parameter vector.

        Returns
        -------
        float or jnp.ndarray
            The plant parameter when the sizes are parameters, else the value
            the unit was built with.
        """
        if self.size_parameters:
            return self._setting(name, params_unit)
        return getattr(self, name)

    def volume_at(self, params_unit):
        """The unit's liquid volume (m³) at ``params_unit``.

        Parameters
        ----------
        params_unit : jnp.ndarray or None
            The unit's parameter vector.

        Returns
        -------
        float or jnp.ndarray
            The volume.
        """
        return self._size("volume", params_unit)


def unit_volume(plant, name: str, params=None):
    """The liquid volume (m³) of the plant's unit ``name`` at ``params``.

    The one reader of a unit's volume for code outside the unit (the heat
    balance, the energy and sludge figures, the solids-retention time), so a
    volume that is a plant parameter is read from the vector everywhere.

    Parameters
    ----------
    plant : Plant
        The plant.
    name : str
        A unit with a fixed volume (:class:`~aquakin.plant.units.FixedVolumeUnit`).
    params : jnp.ndarray, optional
        The plant's parameter vector, full or kinetic-only (the built volume
        when ``None``).

    Returns
    -------
    float or jnp.ndarray
        The volume.

    Raises
    ------
    TypeError
        When the unit has no fixed volume.
    """
    unit = unit_as(plant.units, name, FixedVolumeUnit)
    if params is None:
        return unit.volume_at(None)
    return unit.volume_at(plant._params_for_unit(name, plant._coerce_params(params)))
