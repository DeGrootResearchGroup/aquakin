"""Unit strings: the currency-token dimension algebra and the tolerant parser.

A *currency-aware* dimensional analysis. Units are modelled as a free abelian
group over **currency tokens** -- ``{g, mol, m, L, d, s, COD, N, O2, P, S, C,
...}`` -- where ``COD`` / ``N`` / ``O2`` are **distinct base dimensions**, not
labels on mass. This catches the bug a plain SI 7-vector cannot: ``g_COD/m3``
and ``g_N/m3`` are both mass/volume, but they carry different *currencies*, so
mixing them (a dropped factor, a Monod term comparing two different currencies)
is a real authoring error.

The symbol ``dm`` is always the decimetre (0.1 m), as in SI: ``dm3``,
``dm^3``, ``mol/dm3`` and ``g/dm3`` are volumes and concentrations (``1 dm3`` is
exactly ``1 L``). A bare ``d`` is the day wherever it is not followed by ``m``
(``1/d``, ``m3/d``, ``g/m3/d``, ``kg/d``). A product of a day and a metre is
written with a separator (``d*m`` or ``d m``); a word such as ``dmol`` or ``dmg``
that runs a day into another unit is not parsed (it is *unknown*) rather than
read as a product.

The conversions between units are in :mod:`aquakin.utils.unit_convert`, the
dimensional audit of rate expressions in :mod:`aquakin.utils.units`.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from fractions import Fraction

# --- the currency-token dimension algebra -----------------------------------


@dataclass(frozen=True)
class Dimension:
    """A free-abelian-group element over currency tokens: ``token -> exponent``.

    Exponents are :class:`fractions.Fraction` so half-order kinetics
    (``[S]**0.5``) are exact. An empty map is *dimensionless*. ``Dimension`` is
    immutable and hashable; ``*`` / ``/`` add / subtract exponents and ``**``
    scales them, so it forms the unit group used to propagate units through a
    rate expression. ``None`` (never a ``Dimension``) is reserved for *unknown*.
    """

    tokens: frozenset  # frozenset of (token, Fraction) pairs with nonzero exp

    def __init__(self, mapping: dict | None = None):
        cleaned = {k: Fraction(v) for k, v in (mapping or {}).items() if Fraction(v) != 0}
        object.__setattr__(self, "tokens", frozenset(cleaned.items()))

    def as_dict(self) -> dict:
        return dict(self.tokens)

    @property
    def is_dimensionless(self) -> bool:
        return not self.tokens

    def __mul__(self, other: Dimension) -> Dimension:
        d = self.as_dict()
        for k, v in other.tokens:
            d[k] = d.get(k, Fraction(0)) + v
        return Dimension(d)

    def __truediv__(self, other: Dimension) -> Dimension:
        d = self.as_dict()
        for k, v in other.tokens:
            d[k] = d.get(k, Fraction(0)) - v
        return Dimension(d)

    def __pow__(self, exponent) -> Dimension:
        e = Fraction(exponent)
        return Dimension({k: v * e for k, v in self.tokens})

    def __str__(self) -> str:
        if self.is_dimensionless:
            return "-"
        items = sorted(self.tokens)
        num = [(k, v) for k, v in items if v > 0]
        den = [(k, -v) for k, v in items if v < 0]

        def fmt(pairs):
            return ".".join(k if v == 1 else f"{k}^{v}" for k, v in pairs)

        if not den:
            return fmt(num)
        return f"{fmt(num) or '1'}/{fmt(den)}"

    def __repr__(self) -> str:
        return f"Dimension({self})"


DIMENSIONLESS = Dimension()


# --- the tolerant unit-string parser ----------------------------------------

# The SI prefixes a mass or an amount of substance may carry, and their factors.
# Micro is written ``u``; the micro sign (U+00B5) and the Greek mu (U+03BC) are
# rewritten to it before parsing.
_PREFIXES = {"k": 1.0e3, "m": 1.0e-3, "u": 1.0e-6, "n": 1.0e-9}
# The base symbols that take every prefix in ``_PREFIXES``.
_PREFIXED_BASES = ("g", "mol")
_PREFIXED_SYMBOLS = {
    prefix + base: (base, factor)
    for base in _PREFIXED_BASES
    for prefix, factor in _PREFIXES.items()
}


# Other scaled symbols, each ``symbol -> (unit, factor)``: one of the symbol is
# ``factor`` of the unit. Each is read whole, so ``mm`` is the millimetre (not
# m * m), ``ms`` the millisecond, ``mL`` the millilitre and ``ML`` the
# megalitre (not molarity times litre). ``mM`` / ``uM`` are millimolar and
# micromolar, rewritten to ``mmol/L`` / ``umol/L`` after parsing as ``M`` is to
# ``mol/L``. Factors are exact fractions, so a power of one stays exact.
_SCALED_SYMBOLS = {
    "mm": ("m", Fraction(1, 1000)),
    "um": ("m", Fraction(1, 10**6)),
    "cm": ("m", Fraction(1, 100)),
    "km": ("m", Fraction(1000)),
    "mL": ("L", Fraction(1, 1000)),
    "uL": ("L", Fraction(1, 10**6)),
    "kL": ("L", Fraction(1000)),
    "ML": ("L", Fraction(10**6)),
    "ms": ("s", Fraction(1, 1000)),
    "dL": ("L", Fraction(1, 10)),
    "hL": ("L", Fraction(100)),
    "hPa": ("Pa", Fraction(100)),
    "kPa": ("Pa", Fraction(1000)),
    "MPa": ("Pa", Fraction(10**6)),
    "mbar": ("bar", Fraction(1, 1000)),
    "mJ": ("J", Fraction(1, 1000)),
    "kJ": ("J", Fraction(1000)),
    "MJ": ("J", Fraction(10**6)),
}
# Units read only as a whole word, each with the symbols it stands for: a time
# spelled out, a litre in lower case, a power and the few others written as one
# word. Whole words, so that none can be found inside another: were ``l`` a
# symbol like ``L``, ``dl`` would read as a day times a litre. A word comes before
# the symbols, so ``mbar`` is a millibar, not a metre times a bar.
_SPELLINGS = {
    "s": ("sec", "secs", "second", "seconds"),
    "min": ("mins", "minute", "minutes"),
    "h": ("hr", "hrs", "hour", "hours"),
    "d": ("day", "days"),
    "L": ("l",),
    "mL": ("ml",),
    "uL": ("ul",),
    "dL": ("dL", "dl"),
    "hL": ("hL", "hl"),
    **{symbol: (symbol,) for symbol in ("hPa", "kPa", "MPa", "mbar", "J", "mJ", "kJ", "MJ")},
}
_WORDS: dict[str, dict[str, int]] = {
    **{word: {symbol: 1} for symbol, words in _SPELLINGS.items() for word in words},
    "MLD": {"ML": 1, "d": -1},
    "nM": {"nmol": 1, "L": -1},
    **{f"{k}W": {f"{k}J": 1, "s": -1} for k in ("", "m", "k", "M")},
    **{f"{k}Wh": {f"{k}J": 1, "s": -1, "h": 1} for k in ("", "k", "M")},
}
# Words refused, by how each starts, with what to write instead: they differ from a
# common unit only in the case of a letter, so a slip would be a factor of a
# billion, or another quantity, without a word.
_REFUSED = {
    "Mg": "'Mg' is not read, being so close to 'mg': write '1000 kg' for a megagram (a tonne)",
    "mS": "'mS' is not read, being so close to 'ms' (a millisecond), and aquakin has no unit "
    "of conductivity",
}
_REFUSED_RE = re.compile(r"(?<![A-Za-z0-9_^.])(Mg(?![a-z])|mS(?![A-Za-z]))")


def refusal_hint(text: str) -> str:
    """What to write for a unit refused as too close to another, to end a message with.

    Parameters
    ----------
    text : str
        The unit string that could not be read.

    Returns
    -------
    str
        A sentence after a space (``" 'Mg' is not read, ..."``), or ``""``.
    """
    found = _REFUSED_RE.search(text)
    return f" {_REFUSED[found.group(1)]}." if found else ""


#: Those words, longest first.
UNIT_WORDS = sorted(_WORDS, key=len, reverse=True)
_WORD_UNIT_RE = re.compile(f"({'|'.join(UNIT_WORDS)})" + r"(?:\^?([+-]?\d+)|\^([+-]?\d+\.\d+))?")
# The prefixed molarities, by the amount symbol each one's ``M`` becomes.
_PREFIXED_MOLARITY = {"M": "mol", "mM": "mmol", "uM": "umol"}


def unit_base(token: str) -> str:
    """The unprefixed symbol of a parsed unit token.

    ``"g"`` for ``"kg"`` / ``"mg"`` / ``"ug"``, ``"mol"`` for ``"kmol"`` and its
    siblings, ``"L"`` for ``"mL"``, ``"m"`` for ``"mm"``; any other token is
    returned unchanged.

    Parameters
    ----------
    token : str
        A token of a :class:`Dimension` from :func:`parse_units`.

    Returns
    -------
    str
        Its base symbol.
    """
    return _PREFIXED_SYMBOLS.get(token, _SCALED_SYMBOLS.get(token, (token, 1.0)))[0]


def spelled_out(text: str) -> bool:
    """Whether a unit string is one of the words read for a symbol (``"hours"`` for ``h``).

    Parameters
    ----------
    text : str
        A unit string.

    Returns
    -------
    bool
        ``False`` for a symbol, a product of units, or a string that is no unit.
    """
    return text.strip() in _WORDS


_MICRO_SPELLINGS = str.maketrans({"\u00b5": "u", "\u03bc": "u"})

# Unit symbols that may carry an exponent (a trailing signed integer, e.g. ``m3``
# = m^3, ``s-1`` = s^-1, or a caret exponent ``^0.5``). Longest first so the
# scan prefers ``mol`` over ``m``, ``min`` over ``m``, ``mg`` over ``m`` and
# ``dm`` (decimetre) over ``d`` (day). ``M`` is molarity and is normalized to
# ``mol/L`` after parsing.
UNIT_SYMBOLS = sorted(
    [
        *_PREFIXED_SYMBOLS,
        *_PREFIXED_BASES,
        *(s for s in _SCALED_SYMBOLS if s not in _WORDS),
        "min",
        "bar",
        "atm",
        "Pa",
        "dm",
        "m",
        "L",
    ]
    + ["d", "s", "h", *_PREFIXED_MOLARITY, "K"],
    key=len,
    reverse=True,
)
# Chemical "currency" tokens. ``O2`` carries the meaning of oxygen-as-O2;
# ``TSS`` is suspended-solids mass (a distinct currency in the ASM2d/ASM3
# models). These are the distinct base dimensions the check exists to keep
# apart. Longest first (``COD`` before ``C``, ``TSS`` before ``S``).
_CURRENCY_TOKENS = ["COD", "TSS", "O2", "N", "P", "S", "C"]

_SUPERSCRIPT_TO_ASCII = str.maketrans(
    {
        "⁰": "0",
        "¹": "1",
        "²": "2",
        "³": "3",
        "⁴": "4",
        "⁵": "5",
        "⁶": "6",
        "⁷": "7",
        "⁸": "8",
        "⁹": "9",
        "⁻": "-",
        "⁺": "+",
    }
)

_WORD_RE = re.compile(r"[A-Za-z0-9_^.+\-]+")
_NUMBER_RE = re.compile(r"^[+-]?\d+(\.\d+)?$")


def _match_longest(word: str, pos: int, options) -> str | None:
    for opt in options:
        if word.startswith(opt, pos):
            return opt
    return None


def _read_exponent(word: str, pos: int):
    """Read an exponent at ``pos``: ``^<frac>`` or a trailing signed integer.

    Returns ``(Fraction, new_pos)``; defaults to ``(1, pos)`` when none is
    present. ``None`` signals a malformed exponent (the whole unit is unknown).
    """
    if pos < len(word) and word[pos] == "^":
        m = re.match(r"\^([+-]?\d+(?:\.\d+)?)", word[pos:])
        if not m:
            return None
        return Fraction(m.group(1)), pos + m.end()
    m = re.match(r"[+-]?\d+", word[pos:])
    if m:
        return Fraction(m.group(0)), pos + m.end()
    return Fraction(1), pos


def _tokenize_word(word: str) -> Dimension | None:
    """Turn one space/operator-free unit word into a :class:`Dimension`.

    Handles the regular dialects: ``g_COD``, ``gCOD``, ``g_O2``, ``m3``, ``mol``,
    ``M-1``, ``s-1``, ``gO2^0.5``. A bare number is dimensionless. Returns
    ``None`` (unknown) for anything it cannot fully consume -- e.g. the dotted
    ``COD.m-3`` ADM dialect -- so unparseable annotations are skipped, not
    flagged.
    """
    if _NUMBER_RE.match(word):
        return DIMENSIONLESS
    spelled = _WORD_UNIT_RE.fullmatch(word)
    if spelled is not None:
        name, whole, part = spelled.groups()
        return Dimension(_WORDS[name]) ** Fraction(whole or part or 1)
    if _REFUSED_RE.match(word):
        return None
    d: dict = {}
    pos = 0
    n = len(word)
    while pos < n:
        if word[pos] == "_":
            pos += 1
            continue
        sym = _match_longest(word, pos, UNIT_SYMBOLS)
        if sym is not None:
            pos += len(sym)
            exp = _read_exponent(word, pos)
            if exp is None:
                return None
            e, pos = exp
            d[sym] = d.get(sym, Fraction(0)) + e
            continue
        cur = _match_longest(word, pos, _CURRENCY_TOKENS)
        if cur is not None:
            pos += len(cur)
            # A caret exponent may bind to a currency token (``O2^0.5``).
            if pos < n and word[pos] == "^":
                exp = _read_exponent(word, pos)
                if exp is None:
                    return None
                e, pos = exp
            else:
                e = Fraction(1)
            d[cur] = d.get(cur, Fraction(0)) + e
            continue
        return None
    return Dimension(d)


def _normalise_molarity(dim: Dimension) -> Dimension:
    """Rewrite the molarity tokens ``M`` / ``mM`` / ``uM`` as ``mol/L`` /
    ``mmol/L`` / ``umol/L``, so the ``mol/L`` and ``M-1 s-1`` dialects resolve
    to the same group elements."""
    md = dim.as_dict()
    out = Dimension()
    for token, amount in _PREFIXED_MOLARITY.items():
        m = md.pop(token, None)
        if m is not None:
            out = out * Dimension({amount: m, "L": -m})
    return Dimension(md) * out


def parse_units(text: str) -> Dimension | None:
    """Parse a unit string into a :class:`Dimension`, or ``None`` if unknown.

    Parameters
    ----------
    text : str
        A unit string in any of the shipped dialects, e.g. ``"g_COD/m3"``,
        ``"1/d"``, ``"M-1 s-1"``, ``"m3/(g_COD*d)"``, ``"gO2^0.5/m/d"``,
        ``"mol/L"``, ``"mol/dm3"``, ``"umol/L"``. A mass or an amount of
        substance takes the prefix ``k``, ``m``, ``n`` or micro (``u``, or either
        ``µ`` character). A time may be spelled out (``"1/day"``, ``"hours"``),
        a litre written ``l``, and an energy or a power given in joules or watts
        (``"kWh/m3"``); ``%`` is a hundredth. An exponent may be a trailing integer
        (``m3``), a caret (``m^3``) or ``**`` (``m**3``). The display form is
        accepted too: Unicode superscripts (``m³``) and the multiplication dot
        (``g_COD·m⁻³`` == ``g_COD*m-3``).

    Returns
    -------
    Dimension or None
        The parsed dimension. ``"-"`` (or ``"1"``, ``"dimensionless"``,
        ``"unitless"``, ``"none"``) is the dimensionless ``Dimension()``. A blank string, or any string this tolerant parser
        cannot fully consume, returns ``None`` (treated as *unknown* / skipped by
        the check) rather than raising.
    """
    parsed = parse_scaled_units(text)
    return None if parsed is None else parsed[0]


# What a modeller writes for "no unit", besides a number.
_PURE_NUMBER = {"-", "dimensionless", "unitless", "none"}


@functools.lru_cache(maxsize=4096)
def parse_scaled_units(text: str) -> tuple[Dimension, float] | None:
    """Parse a unit string into its dimension and the number it carries.

    A unit may be written with a number in it: ``"1000 m3/d"`` is a thousand
    cubic metres a day, ``"1/(2 d)"`` half a per-day. :func:`parse_units` gives
    only the dimension (``m^3/d``); a conversion needs the number too, which is
    what this returns.

    The result of each text is kept: a model's unit strings are read again on
    many calls (:attr:`CompiledModel.time_unit`, the checks after a solve), and
    the reading depends on the text alone.

    Parameters
    ----------
    text : str
        A unit string, as :func:`parse_units` reads it.

    Returns
    -------
    tuple of (Dimension, float) or None
        The dimension and the numeric factor (1.0 for a unit without one), or
        ``None`` where :func:`parse_units` gives ``None``.

    Examples
    --------
    >>> parse_scaled_units("1000 m3/d")
    (Dimension(m^3/d), 1000.0)
    """
    if text is None:
        return None
    # Accept the display multiplication dot (U+00B7 '·', U+22C5 '⋅') as '*', so
    # the prettified form round-trips through the parser.
    # ``**`` is the Python spelling of the caret exponent (``dm**3`` == ``dm^3``);
    # it is rewritten first so the lexer never reads it as two multiplications.
    s = text.translate(_SUPERSCRIPT_TO_ASCII).translate(_MICRO_SPELLINGS).replace("**", "^")
    s = s.replace("·", "*").replace("⋅", "*").strip()
    if s == "":
        return None
    if s in _PURE_NUMBER:
        return DIMENSIONLESS, 1.0
    parsed = _parse_scaled_product(s)
    if parsed is None:
        return None
    return _normalise_molarity(parsed[0]), parsed[1]


def _parse_product(s: str) -> Dimension | None:
    """Parse a product/quotient of unit words with ``*`` ``/`` and parentheses.

    ``*`` and juxtaposition multiply; ``/`` divides; both associate left to
    right (``a/b/c`` == ``a.b^-1.c^-1``); parentheses group. Returns ``None`` if
    any word or the bracket structure is unparseable.
    """
    parsed = _parse_scaled_product(s)
    return None if parsed is None else parsed[0]


def _parse_scaled_product(s: str) -> tuple[Dimension, float] | None:
    """:func:`_parse_product`, with the product of the numbers it holds."""
    toks = _lex(s)
    if toks is None:
        return None
    parser = _ProductParser(toks)
    try:
        dim, scale = parser.parse()
    except _ParseError:
        return None
    if parser.pos != len(toks):
        return None
    return dim, scale


class _ParseError(Exception):
    pass


def _lex(s: str):
    """Split a unit string into ``(`` ``)`` ``/`` ``*`` and word tokens.

    A space separates words (implicit multiply). Returns ``None`` on an
    unexpected character so the whole unit is treated as unknown.
    """
    toks = []
    i = 0
    while i < len(s):
        c = s[i]
        if c.isspace():
            i += 1
        elif c == "%":
            # Its own word, or after a number ("7%"): "mol%" is no hundredth of a mole.
            joined = i > 0 and s[i - 1] not in " ()/*" and not _NUMBER_RE.match(toks[-1])
            if joined or s[i + 1 : i + 2] not in ("", " ", ")", "/", "*"):
                return None
            toks.append(c)
            i += 1
        elif c in "()/*":
            toks.append(c)
            i += 1
        else:
            m = _WORD_RE.match(s, i)
            if not m or m.start() != i:
                return None
            toks.append(m.group(0))
            i = m.end()
    return toks


class _ProductParser:
    """Tiny left-to-right parser for the unit-string product grammar."""

    def __init__(self, toks):
        self.toks = toks
        self.pos = 0

    def _peek(self):
        return self.toks[self.pos] if self.pos < len(self.toks) else None

    def parse(self) -> tuple[Dimension, float]:
        """The dimension of the product read, and the product of its numbers."""
        dim, scale = self._factor()
        while True:
            t = self._peek()
            if t == "/":
                self.pos += 1
                d, f = self._factor()
                dim, scale = dim / d, scale / f
            elif t == "*" or (t is not None and t != ")"):
                # "*", or juxtaposition, e.g. "M-1 s-1" or "(..)(..)" -> multiply
                if t == "*":
                    self.pos += 1
                d, f = self._factor()
                dim, scale = dim * d, scale * f
            else:
                break
        return dim, scale

    def _factor(self) -> tuple[Dimension, float]:
        t = self._peek()
        if t == "(":
            self.pos += 1
            inner = self.parse()
            if self._peek() != ")":
                raise _ParseError("unbalanced parenthesis")
            self.pos += 1
            return inner
        if t is None or t in ")/*":
            raise _ParseError("expected a unit word")
        self.pos += 1
        if t == "%":
            return DIMENSIONLESS, 0.01
        if _NUMBER_RE.match(t):
            # A number is dimensionless, but it scales the unit ("1000 m3/d").
            return DIMENSIONLESS, float(t)
        word = _tokenize_word(t)
        if word is None:
            raise _ParseError(f"unparseable unit word {t!r}")
        return word, 1.0
