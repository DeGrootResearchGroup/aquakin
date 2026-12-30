"""Scale-aware comparison and conversion of unit strings.

Both sides are parsed with :func:`aquakin.utils.unit_parse.parse_units` and
expressed in base symbols, so ``mg/L`` matches ``g/m3`` and ``kgCOD/m3`` converts
to ``g_COD/m3`` by a factor of 1000.
"""

from __future__ import annotations

import re
from fractions import Fraction

from aquakin.utils.unit_parse import (
    _CURRENCY_TOKENS,
    _PREFIXED_SYMBOLS,
    _SCALED_SYMBOLS,
    Dimension,
    parse_scaled_units,
    parse_units,
    spelled_out,
)

# --- scale-aware comparison ---------------------------------------------------

#: Spellings of a Celsius temperature unit. They are not parsed (``C`` is the
#: carbon currency), so code reading a declared temperature unit checks this set.
CELSIUS_SPELLINGS = frozenset(
    {"c", "degc", "deg_c", "°c", "℃", "celsius", "degree_celsius", "degrees_celsius"}
)

#: Spellings of a kelvin temperature unit, compared lower-cased like
#: :data:`CELSIUS_SPELLINGS`.
KELVIN_SPELLINGS = frozenset({"k", "kelvin", "kelvins"})


def temperature_scale(units: str) -> str | None:
    """The temperature scale a unit string names, if it names one.

    Parameters
    ----------
    units : str
        A unit string, compared without surrounding space or case.

    Returns
    -------
    str or None
        ``"kelvin"`` or ``"celsius"``, or ``None`` for a blank string or a unit
        that is not a temperature.

    Examples
    --------
    >>> temperature_scale("K"), temperature_scale("degC"), temperature_scale("g/m3")
    ('kelvin', 'celsius', None)
    """
    spelled = units.strip().lower()
    if spelled in CELSIUS_SPELLINGS:
        return "celsius"
    if spelled in KELVIN_SPELLINGS:
        return "kelvin"
    return None


# Each scaled symbol -> (base symbol, base exponent, factor), so that one unit of
# the symbol equals ``factor * base**exponent``. Unlisted symbols (``g``, ``mol``,
# ``m``, ``s``, ``Pa``, ``J``, ``K``) are already base symbols. Every factor is an
# exact fraction, so a conversion rounds once, at its end: ``mg/m3`` to ``ug/m3``
# is 1000, where a product of floats gives 1000.0000000000001.
_TO_BASE = {
    "dm": ("m", 1, Fraction(1, 10)),
    **{sym: (base, 1, Fraction(repr(factor))) for sym, (base, factor) in _PREFIXED_SYMBOLS.items()},
    "L": ("m", 3, Fraction(1, 1000)),
    "d": ("s", 1, Fraction(86400)),
    "h": ("s", 1, Fraction(3600)),
    "min": ("s", 1, Fraction(60)),
    "bar": ("Pa", 1, Fraction(10**5)),
    "atm": ("Pa", 1, Fraction(101325)),
}


def _scaled_row(unit: str, factor: Fraction) -> tuple:
    """The ``_TO_BASE`` row of ``factor`` times ``unit``.

    A base unit (``m`` for ``mm``) takes the factor alone; a scaled one (``L``
    for ``mL``) composes with its own row.
    """
    if unit not in _TO_BASE:
        return unit, 1, factor
    base, exponent, unit_factor = _TO_BASE[unit]
    return base, exponent, factor * unit_factor


_TO_BASE.update({sym: _scaled_row(*row) for sym, row in _SCALED_SYMBOLS.items()})


def to_base_units(dim: Dimension) -> tuple[Dimension, float]:
    """Express ``dim`` in base symbols, returning ``(base_dimension, factor)``.

    One unit of ``dim`` equals ``factor`` units of ``base_dimension``: for
    example ``kg/m3`` is ``(g/m3, 1000)`` and ``mg/L`` is ``(g/m3, 1)``.
    Chemical currency tokens (``COD``, ``N``, ...) carry no scale and pass
    through unchanged.
    """
    base, factor = _to_base(dim)
    return base, float(factor)


def _to_base(dim: Dimension) -> tuple[Dimension, Fraction | float]:
    """:func:`to_base_units`, its factor an exact fraction unless a scaled
    symbol has a fractional exponent."""
    out: dict = {}
    factor: Fraction | float = Fraction(1)
    for tok, exp in dim.tokens:
        base, base_exp, f = _TO_BASE.get(tok, (tok, 1, Fraction(1)))
        out[base] = out.get(base, Fraction(0)) + exp * base_exp
        factor *= f**exp
    return Dimension(out), factor


def _drop_currency(dim: Dimension) -> Dimension:
    return Dimension({k: v for k, v in dim.tokens if k not in _CURRENCY_TOKENS})


def _has_currency(dim: Dimension) -> bool:
    return any(k in _CURRENCY_TOKENS for k, _ in dim.tokens)


#: ``g/m3`` in base symbols, the measure of a mass concentration.
_MASS_PER_VOLUME = Dimension({"g": Fraction(1), "m": Fraction(-3)})
_COD_PER_VOLUME = Dimension({**_MASS_PER_VOLUME.as_dict(), "COD": Fraction(1)})


def states_currency(units: str, currency: str) -> bool:
    """Whether a unit string names the chemical currency ``currency``.

    Parameters
    ----------
    units : str
        A unit string, e.g. ``"g_TSS/m3"``.
    currency : str
        A currency token, e.g. ``"TSS"`` or ``"COD"``.

    Returns
    -------
    bool
        ``True`` when ``units`` parses and carries ``currency`` (``g_TSS/m3``
        and ``kg_TSS/m3`` carry ``TSS``; ``g/m3`` carries none), else ``False``.

    Examples
    --------
    >>> states_currency("kg_TSS/m3", "TSS"), states_currency("g/m3", "TSS")
    (True, False)
    """
    dim = parse_units(units)
    return dim is not None and any(k == currency for k, _ in dim.tokens)


def cod_per_unit(units: str | None) -> float | None:
    """COD per unit of a species, read from its declared unit alone.

    Parameters
    ----------
    units : str or None
        The species' unit string.

    Returns
    -------
    float or None
        ``1.0`` for a COD mass per volume (``g_COD/m3``, ``kgCOD/m3``), which
        carries 1 per unit of its own measure; ``0.0`` for any other readable
        unit (moles of a precipitate, g P of stored polyphosphate, g N, g TSS of
        a lumped solids state); ``None`` when the unit cannot be read, so the
        caller decides.

    Examples
    --------
    >>> cod_per_unit("kg_COD/m3"), cod_per_unit("g_TSS/m3"), cod_per_unit("?")
    (1.0, 0.0, None)
    """
    if units is None:
        return None
    dim = parse_units(units)
    if dim is None:
        return None
    if dim.as_dict().get("COD") != 1:
        return 0.0
    return 1.0 if to_base_units(dim)[0] == _COD_PER_VOLUME else 0.0


def names_element_mass(units: str) -> bool:
    """Whether a unit is a mass of one element per volume (``g_N/m3``, ``g_P/m3``).

    Such a species is a content of the solids (``XND``, the nitrogen carried on
    ``XS``) rather than a solid of its own.

    Parameters
    ----------
    units : str
        A unit string.

    Returns
    -------
    bool

    Examples
    --------
    >>> names_element_mass("g_N/m3"), names_element_mass("g/m3"), names_element_mass("g_SS/m3")
    (True, False, False)
    """
    dim = parse_units(units)
    if dim is None or to_base_units(_drop_currency(dim))[0] != _MASS_PER_VOLUME:
        return False
    # ``SS`` (suspended solids) reads as sulfur squared, which is not a sulfur mass.
    currencies = [(k, power) for k, power in dim.tokens if k in _CURRENCY_TOKENS]
    return len(currencies) == 1 and currencies[0] in {(e, 1) for e in ("C", "N", "P", "S")}


def _comparable(a: str, b: str):
    """Parse two unit strings into ``((base_a, factor_a), (base_b, factor_b))``
    for comparison, dropping the chemical currencies unless both state one;
    ``None`` when either string is blank or unparseable."""
    pa, pb = parse_scaled_units(a), parse_scaled_units(b)
    if pa is None or pb is None:
        return None
    return _comparable_dims(pa, pb)


def _comparable_dims(pa: tuple[Dimension, float], pb: tuple[Dimension, float]):
    """:func:`_comparable` of two parsed ``(dimension, scale)`` pairs."""
    (da, scale_a), (db, scale_b) = pa, pb
    if not (_has_currency(da) and _has_currency(db)):
        da, db = _drop_currency(da), _drop_currency(db)
    (base_a, fa), (base_b, fb) = _to_base(da), _to_base(db)
    return (base_a, fa * _exact(scale_a)), (base_b, fb * _exact(scale_b))


def _exact(scale: float) -> Fraction:
    """The number a unit string carries, as it is written (``0.01`` is 1/100)."""
    return Fraction(repr(scale))


def conversion_factor(from_unit: str, to_unit: str) -> float | None:
    """Factor ``f`` with ``x_to = f * x_from`` between two units of one quantity.

    Converts through base symbols, so ``kgCOD/m3`` to ``g_COD/m3`` is ``1000``
    and ``mol/m3`` to ``kmol/m3`` is ``0.001``. Chemical currencies are compared
    only when both strings name one, as in :func:`units_match`. No molar mass is
    applied: a mass and an amount of substance are different quantities.

    Parameters
    ----------
    from_unit, to_unit : str
        Unit strings in any dialect :func:`parse_units` accepts.

    Returns
    -------
    float or None
        The factor, or ``None`` when either string is blank or cannot be
        parsed.

    Raises
    ------
    ValueError
        If the two units measure different quantities (``g/m3`` and
        ``mol/m3``, or ``g_N/m3`` and ``g_COD/m3``).

    Examples
    --------
    >>> conversion_factor("kgCOD/m3", "g_COD/m3")
    1000.0
    """
    pair = _comparable(from_unit, to_unit)
    if pair is None:
        return None
    (base_a, fa), (base_b, fb) = pair
    if base_a != base_b:
        raise ValueError(
            f"cannot convert '{from_unit}' to '{to_unit}': they measure different "
            f"quantities ({base_a} vs {base_b})."
        )
    return float(fa / fb)


def conversion_factor_from(dimension: Dimension, to_unit: str) -> float | None:
    """:func:`conversion_factor` from a parsed dimension (an inferred one,
    :func:`~aquakin.utils.units.expression_dimension`) to a unit string.

    Parameters
    ----------
    dimension : Dimension
        The dimension converted from, at scale 1.
    to_unit : str
        The unit converted to.

    Returns
    -------
    float or None
        The factor, or ``None`` when ``to_unit`` is blank or cannot be parsed.

    Raises
    ------
    ValueError
        If the two measure different quantities.
    """
    pb = parse_scaled_units(to_unit)
    if pb is None:
        return None
    (base_a, fa), (base_b, fb) = _comparable_dims((dimension, 1.0), pb)
    if base_a != base_b:
        raise ValueError(
            f"cannot convert '{dimension}' to '{to_unit}': they measure different "
            f"quantities ({base_a} vs {base_b})."
        )
    return float(fa / fb)


def concentration_scale(unit: str) -> tuple[str, float] | None:
    """How many ``g/m3``, or ``mol/m3``, one of a concentration unit makes.

    Parameters
    ----------
    unit : str
        A species' declared unit.

    Returns
    -------
    tuple[str, float] or None
        ``("g/m3", factor)`` for a mass per volume (``kg_COD/m3`` gives 1000),
        ``("mol/m3", factor)`` for an amount of substance per volume; ``None``
        when ``unit`` is blank or cannot be parsed.

    Raises
    ------
    ValueError
        If ``unit`` parses but is neither a mass nor an amount per volume.
    """
    for reference in ("g/m3", "mol/m3"):
        try:
            factor = conversion_factor(unit, reference)
        except ValueError:
            continue
        return None if factor is None else (reference, float(factor))
    raise ValueError(f"'{unit}' is neither a mass nor an amount of substance per volume.")


#: The mass a concentration's unit counts, less its prefix: ``COD`` in ``mg_COD/L``.
_MASS_COUNTED = re.compile(r"\s*[kmnuµμ]?g([^/]*?)\s*/")


def per_cubic_metre(unit: str) -> tuple[float, str]:
    """A concentration's unit written per m³, for a load ``Q·C`` of a flow in m³.

    Parameters
    ----------
    unit : str
        The unit of ``C``, as :func:`concentration_scale` reads it.

    Returns
    -------
    factor : float
        ``C`` in the unit returned, per ``C`` in ``unit``.
    unit : str
        ``g…/m³`` or ``mol/m³`` for a unit on another volume. A unit per m³
        already, and one that is no mass or amount per volume, comes back as it is.

    Examples
    --------
    >>> per_cubic_metre("gCOD/L")
    (1000.0, 'gCOD/m³')
    >>> per_cubic_metre("mg_COD/m³")
    (1.0, 'mg_COD/m³')
    """
    if unit.endswith("/m³"):
        return 1.0, unit
    try:
        scale = concentration_scale(unit)
    except ValueError:  # not a concentration
        return 1.0, unit
    if scale is None:
        return 1.0, unit
    base, factor = scale
    if base == "mol/m3":
        return factor, "mol/m³"
    return factor, f"g{_mass_counted(unit)}/m³"


def _mass_counted(unit: str) -> str:
    """What a mass concentration's unit counts: as written before the slash
    (``_COD`` in ``mg_COD/L``), else by its name (``COD`` in ``gCOD L^-1``, or
    behind a number), else nothing."""
    counted = _MASS_COUNTED.match(unit)
    if counted:
        return counted.group(1)
    dim = parse_units(unit)
    assert dim is not None  # the caller has read it as a concentration
    # ``SS`` reads as sulfur squared, so a name is repeated by its power.
    counts = sorted((name, power) for name, power in dim.tokens if name in _CURRENCY_TOKENS)
    return "".join(name * int(power) for name, power in counts)


def check_time_unit(time_unit: str, what: str = "time_unit") -> None:
    """Refuse ``time_unit`` unless it is a unit of time (``'d'``, ``'h'``, ``'min'``).

    A clock is compared by its symbol, so one spelled out (``'days'``) is refused
    too, with the symbol to write.

    Parameters
    ----------
    time_unit : str
        The unit to check.
    what : str, optional
        What the unit is given as, for the message (default ``"time_unit"``).

    Raises
    ------
    ValueError
        If ``time_unit`` cannot be read, is not a time or is spelled out.
    """
    try:
        to_days = conversion_factor(time_unit, "d")
    except ValueError:
        to_days = None
    if to_days is None or spelled_out(time_unit):
        written = f" Write {str(parse_units(time_unit))!r}." if to_days is not None else ""
        raise ValueError(
            f"{what} must be a unit of time such as 'd', 'h', 'min' or 's'; got {time_unit!r}."
            f"{written}"
        )


def units_match(a: str, b: str, *, rtol: float = 1e-9) -> bool | None:
    """Whether two unit strings denote the same unit, scale included.

    Unlike the rate-expression check (which compares symbols exactly), this
    converts both sides to base symbols first, so ``mg/L`` matches ``g/m3`` and
    ``m3/d`` matches ``m3/d`` but ``kgCOD/m3`` does not match ``g_COD/m3`` (a
    factor of 1000) and ``1/s`` does not match ``1/d``. Chemical currencies are
    compared only when **both** strings name one, so a bare ``g/m3`` or
    ``mg/L`` matches ``g_COD/m3`` (the currency is simply unstated).

    Parameters
    ----------
    a, b : str
        Unit strings in any dialect :func:`parse_units` accepts.
    rtol : float, optional
        Relative tolerance on the scale factor.

    Returns
    -------
    bool or None
        ``True``/``False``, or ``None`` when either string is blank or cannot be
        parsed (unknown, so not comparable).

    Examples
    --------
    >>> units_match("mg/L", "g_COD/m3")
    True
    >>> units_match("kgCOD/m3", "g_COD/m3")
    False
    """
    pair = _comparable(a, b)
    if pair is None:
        return None
    (base_a, fa), (base_b, fb) = pair
    if base_a != base_b:
        return False
    return abs(fa - fb) <= rtol * max(abs(fa), abs(fb))
