"""The plant parameters that set when an expression switches, and their refusal.

An influent pattern, a setpoint schedule and a control law can write a switch
whose time, or level, is a named constant: ``step(t - t_on)``. That constant is
a plant parameter like any other, and a solve at another value of it is right.
Its *derivative* is not available: moving the switch by ``dt`` changes the
solution by the jump in the right-hand side times ``dt``, and no sensitivity
route carries that term, since ``step`` has a zero derivative wherever it has
one. The column would read as 0: a fit would never move the parameter and a
screen would call it uninfluential. So every entry point that differentiates by
named parameters refuses it.

``floor`` and ``mod`` jump as ``step`` does, so a constant that sets when one does
(the period ``P`` of ``mod(t, P)``) is refused too, except where the expression
around the call does not jump: ``sin(2*pi*mod(t, P)/P)``
(:func:`~aquakin.core.jumps.jump_constants`).
"""

from __future__ import annotations

from collections.abc import Iterable

from aquakin.plant.influent import InfluentExpression
from aquakin.plant.layout import on_structure
from aquakin.plant.units import SwitchConstantUnit


@on_structure
def switch_parameters(plant) -> list[str]:
    """The names of the plant's parameters that set when a ``step()`` switches,
    or where a ``floor()`` or ``mod()`` makes an expression jump.

    Parameters
    ----------
    plant : Plant
        The plant.

    Returns
    -------
    list of str
        ``"<influent>.<constant>"`` and ``"<unit>.<constant>"`` names, sorted.
    """
    named = [
        (name, series.switch_constants())
        for name, series in plant.influents.items()
        if isinstance(series, InfluentExpression)
    ]
    named += [
        (name, unit.switch_constants())
        for name, unit in plant.units.items()
        if isinstance(unit, SwitchConstantUnit)
    ]
    return sorted(f"{name}.{constant}" for name, constants in named for constant in constants)


def refuse_switch_parameters(plant, names: Iterable[str], argument: str) -> None:
    """Refuse to differentiate by a parameter of :func:`switch_parameters`.

    Parameters
    ----------
    plant : Plant
        The plant.
    names : iterable of str
        The parameters the caller differentiates by.
    argument : str
        The argument they were given in, for the message (``"wrt"``).

    Raises
    ------
    ValueError
        If one of ``names`` is one of them.
    """
    chosen = set(names)
    refused = [name for name in switch_parameters(plant) if name in chosen]
    if refused:
        constant = refused[0].split(".", 1)[1]
        raise ValueError(
            f"{', '.join(map(repr, refused))} in {argument} sets when a step() switches, or "
            f"where a floor() or mod() makes a value jump, and the derivative of a solve by that "
            f"is not available: it would leave out the jump that moves. Leave it "
            f"out of {argument} (aquakin.plant.plant_profile_likelihood over it needs no derivative), or write the "
            f"switch smoothly, such as 1/(1 + exp(-(t - {constant})/w)) with a small width w; a "
            f"mod() is taken where nothing jumps, as in sin(2*pi*mod(t, P)/P)."
        )
