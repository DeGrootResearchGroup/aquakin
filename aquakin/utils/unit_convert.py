"""Scale-aware comparison and conversion of unit strings.

Both sides are parsed with :func:`aquakin.utils.unit_parse.parse_units` and
expressed in base symbols, so ``mg/L`` matches ``g/m3`` and ``kgCOD/m3`` converts
to ``g_COD/m3`` by a factor of 1000.
"""

from __future__ import annotations

from fractions import Fraction

from aquakin.utils.unit_parse import _CURRENCY_TOKENS, _PREFIXED_SYMBOLS, Dimension, parse_units

# --- scale-aware comparison ---------------------------------------------------

#: Spellings of a Celsius temperature unit. They are not parsed (``C`` is the
#: carbon currency), so code reading a declared temperature unit checks this set.
CELSIUS_SPELLINGS = frozenset(
    {"c", "degc", "deg_c", "°c", "℃", "celsius", "degree_celsius", "degrees_celsius"}
)

# Each scaled symbol -> (base symbol, base exponent, factor), so that one unit of
# the symbol equals ``factor * base**exponent``. Unlisted symbols (``g``, ``mol``,
# ``m``, ``s``, ``Pa``, ``K``) are already base symbols. A factor given as a
# ``Fraction`` is exact, so an integer power of it is too: ``dm3`` is exactly
# ``1e-3 m3`` (one litre), where the float ``0.1 ** 3`` is not.
_TO_BASE = {
    "dm": ("m", 1, Fraction(1, 10)),
    **{sym: (base, 1, factor) for sym, (base, factor) in _PREFIXED_SYMBOLS.items()},
    "L": ("m", 3, 1.0e-3),
    "d": ("s", 1, 86400.0),
    "h": ("s", 1, 3600.0),
    "min": ("s", 1, 60.0),
    "bar": ("Pa", 1, 1.0e5),
}


def to_base_units(dim: Dimension) -> tuple[Dimension, float]:
    """Express ``dim`` in base symbols, returning ``(base_dimension, factor)``.

    One unit of ``dim`` equals ``factor`` units of ``base_dimension``: for
    example ``kg/m3`` is ``(g/m3, 1000)`` and ``mg/L`` is ``(g/m3, 1)``.
    Chemical currency tokens (``COD``, ``N``, ...) carry no scale and pass
    through unchanged.
    """
    out: dict = {}
    factor = 1.0
    for tok, exp in dim.tokens:
        base, base_exp, f = _TO_BASE.get(tok, (tok, 1, 1.0))
        out[base] = out.get(base, Fraction(0)) + exp * base_exp
        if isinstance(f, Fraction) and exp.denominator == 1:
            factor *= float(f**exp)
        else:
            factor *= f ** float(exp)
    return Dimension(out), factor


def _drop_currency(dim: Dimension) -> Dimension:
    return Dimension({k: v for k, v in dim.tokens if k not in _CURRENCY_TOKENS})


def _has_currency(dim: Dimension) -> bool:
    return any(k in _CURRENCY_TOKENS for k, _ in dim.tokens)


def _comparable(a: str, b: str):
    """Parse two unit strings into ``((base_a, factor_a), (base_b, factor_b))``
    for comparison, dropping the chemical currencies unless both state one;
    ``None`` when either string is blank or unparseable."""
    da, db = parse_units(a), parse_units(b)
    if da is None or db is None:
        return None
    if not (_has_currency(da) and _has_currency(db)):
        da, db = _drop_currency(da), _drop_currency(db)
    return to_base_units(da), to_base_units(db)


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
    return fa / fb


def check_time_unit(time_unit: str, what: str = "time_unit") -> None:
    """Refuse ``time_unit`` unless it is a unit of time (``'d'``, ``'h'``, ``'min'``).

    Parameters
    ----------
    time_unit : str
        The unit to check.
    what : str, optional
        What the unit is given as, for the message (default ``"time_unit"``).

    Raises
    ------
    ValueError
        If ``time_unit`` cannot be read or is not a time.
    """
    try:
        to_days = conversion_factor(time_unit, "d")
    except ValueError:
        to_days = None
    if to_days is None:
        raise ValueError(
            f"{what} must be a unit of time such as 'd', 'h', 'min' or 's'; got {time_unit!r}."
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
