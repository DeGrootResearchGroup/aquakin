"""The temperatures a plant's parameter vector sets, checked for the wrong scale.

A unit's static temperature (``"<unit>.T"``, in kelvin like every plant
temperature) and the named constants of an influent's temperature expression
(``"<influent>.<constant>"``, on the scale the influent declares) are plant
parameters, so a sweep or a study can set them. A value on the other scale
there (``tank.T = 15``) runs the kinetics some 270 kelvin cold and gives finite
numbers, as a Celsius condition given to a reactor would;
:func:`checked_temperatures` refuses it with the one
check every other entry point uses
(:func:`~aquakin.core.temperature.refuse_temperature_on_other_scale`).

It can run only where the values are known. Under ``jax.jit``, ``jax.grad`` or
``jax.vmap`` the parameters are traced and are not checked: the plant sees only
tracers, and the values come from the caller's own function. An influent's
expression is read at ``t = 0`` (:meth:`InfluentExpression.check_temperature_scale
<aquakin.plant.influent.InfluentExpression.check_temperature_scale>`), so one
that reads on its scale there and leaves it later is not found. An influent's
``"<influent>.T_offset"`` shifts a temperature; it is not on a scale and is not
checked.
"""

from __future__ import annotations

from aquakin.core.temperature import refuse_temperature_on_other_scale
from aquakin.core.tracing import is_traced
from aquakin.plant.flow_setpoint import influent_constant_values
from aquakin.plant.influent import InfluentExpression
from aquakin.plant.kinetic import KineticUnit
from aquakin.plant.units import unit_model
from aquakin.utils.unit_convert import temperature_scale


def refuse_unread_temperature(name: str, unit, what: str) -> None:
    """Refuse a temperature given to a unit whose model reads it under another name.

    A plant hands a model its temperature as the condition ``T``. A model that calls
    it something else (``Temp``, in K) keeps the value its unit was built with, and
    ran at that whatever the plant's temperature was.

    Parameters
    ----------
    name : str
        The unit.
    unit : object
        It; one without a model, or whose model declares ``T`` or no temperature,
        passes.
    what : str
        The temperature that would be ignored, for the message.

    Raises
    ------
    ValueError
        Naming the unit, its model and the condition to rename.
    """
    model = unit_model(unit)
    if model is None or "T" in model.condition_units:
        return
    named = [c for c, u in model.condition_units.items() if temperature_scale(u) is not None]
    if named:
        raise ValueError(
            f"unit '{name}' would ignore {what}: its model '{model.name}' calls its "
            f"temperature '{named[0]}', and a plant gives a model its temperature as 'T'. "
            f"Rename the condition to 'T' in the model file."
        )


def refuse_unread_temperatures(plant, units, what: str) -> None:
    """:func:`refuse_unread_temperature` of the units named (``None``: every one)."""
    for name, unit in plant.units.items():
        if units is None or name in units:
            refuse_unread_temperature(name, unit, what)


def refuse_ignored_influent_temperature(plant) -> None:
    """:func:`refuse_unread_temperature` of each unit, where an influent carries a
    temperature."""
    carrying = next((n for n, s in plant.influents.items() if s.T is not None), None)
    if carrying is not None:
        refuse_unread_temperatures(plant, None, f"the temperature of influent '{carrying}'")


def checked_temperatures(plant, params):
    """``params``, refused if a temperature it sets is on the other scale.

    Checks each kinetic unit's ``"<unit>.T"`` (kelvin), and the temperature of
    each influent expression whose named constants ``params`` sets, read with
    them on its declared scale. A traced ``params`` is not checked (the module docstring says what that
    leaves out).

    Parameters
    ----------
    plant : Plant
        The plant, its parameter layout built.
    params : jnp.ndarray
        The plant's full parameter vector.

    Returns
    -------
    jnp.ndarray
        ``params``, unchanged.

    Raises
    ------
    ValueError
        If a temperature reads as the other scale; the message names the
        parameter or the influent and gives the value to pass.
    """
    if is_traced(params):
        return params
    index = plant._plant_param_index()
    for name, unit in plant.units.items():
        key = f"{name}.T"
        if isinstance(unit, KineticUnit) and key in index:
            refuse_temperature_on_other_scale(
                params[index[key]], "kelvin", what=f"the plant parameter '{key}'"
            )
    for name, series in plant.influents.items():
        values = influent_constant_values(plant, name, params)
        if isinstance(series, InfluentExpression) and values is not None:
            series.check_temperature_scale(
                values, owner=f"influent '{name}' (at these parameters):"
            )
    return params
