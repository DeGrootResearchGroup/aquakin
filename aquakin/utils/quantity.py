"""What a number is in: the unit of a setting, declared in its annotation.

A setting states its unit where it states its type::

    volume: Volume                               # Annotated[float, InUnit("m3")]
    k_p: Annotated[float, InUnit("m3/({clock}*bar)")]

so the constructor, the catalogue a front end reads and the documentation have one
statement of it. A declaration is one of

- :class:`InUnit`: a unit, which may hold ``{clock}`` (the plant's time unit) or the
  name of another setting in braces, for the unit of the species that setting names;
  in a function, ``{time_unit}`` is the value of its ``time_unit=`` argument;
- :class:`Temperature`: a temperature scale, whose conversion has an offset;
- :class:`UnitBy`: a unit that another setting chooses;
- :class:`UnitPerKey`: one declaration for each key of a mapping;
- :class:`NoUnit`: none, saying what the number is instead (a fraction, a count);
- :class:`OwnUnit`: a unit only the user's flowsheet determines, saying what does.

:func:`declared` reads the declaration of an annotation written as text. An argument
that takes arrays writes its type out: ``Annotated[ArrayLike, InUnit("m3/d")]``.
"""

from __future__ import annotations

import ast
import inspect
import typing
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Any

from jax.typing import ArrayLike

#: What a number without a unit can be.
NO_UNIT_KINDS = ("fraction", "factor", "count", "exponent base", "logs", "index")


@dataclass(frozen=True)
class InUnit:
    """A number in ``text``.

    Parameters
    ----------
    text : str
        A unit, with ``{clock}`` where the plant's time unit goes
        (``"m3/{clock}"``), or ``{name}`` for the unit the model declares for the
        species that the setting ``name`` holds.
    """

    text: str

    def plain(self) -> dict:
        """The declaration as plain data, for the catalogue."""
        return {"unit": self.text}


@dataclass(frozen=True)
class Temperature:
    """A temperature on the ``scale`` ``"K"`` or ``"degC"``."""

    scale: str = "K"

    def plain(self) -> dict:
        """The declaration as plain data, for the catalogue."""
        return {"unit": self.scale, "temperature": True}


@dataclass(frozen=True)
class UnitBy:
    """A number whose unit the setting ``setting`` chooses: ``(value, unit)`` pairs."""

    setting: str
    units: tuple[tuple[str, str], ...]

    def plain(self) -> dict:
        """The declaration as plain data, for the catalogue."""
        return {"by": self.setting, "units": dict(self.units)}


@dataclass(frozen=True)
class NoUnit:
    """A number without a unit, of one of the :data:`NO_UNIT_KINDS`."""

    kind: str

    def __post_init__(self):
        if self.kind not in NO_UNIT_KINDS:
            raise ValueError(f"{self.kind!r} is not one of {NO_UNIT_KINDS}")

    def plain(self) -> dict:
        """The declaration as plain data, for the catalogue."""
        return {"none": self.kind}


@dataclass(frozen=True)
class OwnUnit:
    """A number in a unit that only the user's flowsheet determines: that of ``what``
    (the signal a controller drives, an expression that reads a constant)."""

    what: str

    def plain(self) -> dict:
        """The declaration as plain data, for the catalogue."""
        return {"own": self.what}


@dataclass(frozen=True)
class UnitPerKey:
    """A mapping whose values each have their own declaration: ``(key, declaration)``
    pairs."""

    units: tuple[tuple[str, Any], ...]

    def plain(self) -> dict:
        """The declaration as plain data, for the catalogue."""
        return {"keys": {key: unit.plain() for key, unit in self.units}}


Declaration = InUnit | Temperature | UnitBy | NoUnit | OwnUnit | UnitPerKey

Volume = Annotated[float, InUnit("m3")]
Area = Annotated[float, InUnit("m2")]
Length = Annotated[float, InUnit("m")]
Percent = Annotated[float, InUnit("%")]
Kelvin = Annotated[float, Temperature("K")]
#: On the plant's clock: a volume, a length or one per time, and a time.
Flow = Annotated[float, InUnit("m3/{clock}")]
Velocity = Annotated[float, InUnit("m/{clock}")]
Rate = Annotated[float, InUnit("1/{clock}")]
Duration = Annotated[float, InUnit("{clock}")]
#: Without a unit.
Fraction = Annotated[float, NoUnit("fraction")]
Factor = Annotated[float, NoUnit("factor")]
Count = Annotated[int, NoUnit("count")]
#: Per day whatever the plant's clock, as the reports give them.
Days = Annotated[float, InUnit("d")]
FlowPerDay = Annotated[float, InUnit("m3/d")]
EnergyPerDay = Annotated[float, InUnit("kWh/d")]
Pressure = Annotated[float, InUnit("kPa")]
#: The parameter vector of a model or a plant.
Parameters = Annotated[ArrayLike, OwnUnit("each parameter")]
#: The named numbers a setting written as an expression reads.
Constants = Annotated[dict[str, float], OwnUnit("the expression that reads it")]


def declared(annotation: str, namespace: Mapping[str, Any]) -> tuple[str, Declaration | None]:
    """An annotation written as text, without its declaration, and the declaration.

    Parameters
    ----------
    annotation : str
        As in the source: ``"Volume | None"``, ``"Annotated[float, InUnit('m3')]"``.
    namespace : mapping
        The names of the module it was written in.

    Returns
    -------
    base : str
        The types alone: ``"float | None"``.
    declaration : object or None
        ``None`` when the annotation states none.

    Examples
    --------
    >>> from aquakin.utils import quantity
    >>> quantity.declared("Volume | None", vars(quantity))
    ('float | None', InUnit(text='m3'))
    """
    found: list[Declaration] = []

    class Strip(ast.NodeTransformer):
        def visit_Name(self, node):
            return self._without(node) or node

        def visit_Subscript(self, node):
            return self._without(node) or self.generic_visit(node)

        def _without(self, node):
            hint = _annotated(ast.unparse(node), namespace)
            if hint is None:
                return None
            found.extend(m for m in hint.__metadata__ if isinstance(m, Declaration))
            if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Tuple):
                return node.slice.elts[0]  # written out: keep the type as written
            base = hint.__origin__
            plain = base.__name__ if type(base) is type else str(base)
            return ast.parse(plain, mode="eval").body

    tree = Strip().visit(ast.parse(annotation, mode="eval"))
    if len(found) > 1:
        raise ValueError(f"the annotation {annotation!r} declares more than one unit: {found}")
    return ast.unparse(tree), found[0] if found else None


def declarations(call) -> dict[str, tuple[str, Declaration | None]]:
    """:func:`declared` of each argument of a function or class, by name, and of what
    a function returns (``"return"``), where they are annotated."""
    signature = inspect.signature(call)
    annotations = {p.name: p.annotation for p in signature.parameters.values()}
    if not inspect.isclass(call):
        annotations["return"] = signature.return_annotation
    namespace = vars(inspect.getmodule(inspect.unwrap(call)))
    return {
        name: declared(a if isinstance(a, str) else a.__name__, namespace)
        for name, a in annotations.items()
        if a is not inspect.Signature.empty
    }


def _annotated(text: str, namespace: Mapping[str, Any]):
    """The ``Annotated`` type ``text`` names or writes out, or ``None``."""
    if text.startswith("Annotated["):
        holder = type("Holder", (), {"__annotations__": {"x": text}})
        hint = typing.get_type_hints(holder, dict(namespace), include_extras=True)["x"]
    else:
        hint = namespace.get(text)
    return hint if typing.get_origin(hint) is Annotated else None
