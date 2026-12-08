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
_PREFIXES = {"k": 1.0e3, "m": 1.0e-3, "u": 1.0e-6}
# The base symbols that take every prefix in ``_PREFIXES``.
_PREFIXED_BASES = ("g", "mol")
_PREFIXED_SYMBOLS = {
    prefix + base: (base, factor)
    for base in _PREFIXED_BASES
    for prefix, factor in _PREFIXES.items()
}


def unit_base(token: str) -> str:
    """The unprefixed symbol of a parsed unit token.

    ``"g"`` for ``"kg"`` / ``"mg"`` / ``"ug"``, ``"mol"`` for ``"kmol"`` and its
    siblings; any other token is returned unchanged.

    Parameters
    ----------
    token : str
        A token of a :class:`Dimension` from :func:`parse_units`.

    Returns
    -------
    str
        Its base symbol.
    """
    return _PREFIXED_SYMBOLS.get(token, (token, 1.0))[0]


_MICRO_SPELLINGS = str.maketrans({"\u00b5": "u", "\u03bc": "u"})

# Unit symbols that may carry an exponent (a trailing signed integer, e.g. ``m3``
# = m^3, ``s-1`` = s^-1, or a caret exponent ``^0.5``). Longest first so the
# scan prefers ``mol`` over ``m``, ``min`` over ``m``, ``mg`` over ``m`` and
# ``dm`` (decimetre) over ``d`` (day). ``M`` is molarity and is normalized to
# ``mol/L`` after parsing.
_UNIT_SYMBOLS = sorted(
    [*_PREFIXED_SYMBOLS, *_PREFIXED_BASES, "min", "bar", "Pa", "dm", "m", "L"]
    + ["d", "s", "h", "M", "K"],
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
    d: dict = {}
    pos = 0
    n = len(word)
    while pos < n:
        if word[pos] == "_":
            pos += 1
            continue
        sym = _match_longest(word, pos, _UNIT_SYMBOLS)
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
    """Rewrite the molarity token ``M`` as ``mol/L`` so the ``mol/L`` and
    ``M-1 s-1`` dialects resolve to the same group elements."""
    md = dim.as_dict()
    m = md.pop("M", None)
    if m is None:
        return dim
    out = Dimension(md)
    return out * Dimension({"mol": m, "L": -m})


def parse_units(text: str) -> Dimension | None:
    """Parse a unit string into a :class:`Dimension`, or ``None`` if unknown.

    Parameters
    ----------
    text : str
        A unit string in any of the shipped dialects, e.g. ``"g_COD/m3"``,
        ``"1/d"``, ``"M-1 s-1"``, ``"m3/(g_COD*d)"``, ``"gO2^0.5/m/d"``,
        ``"mol/L"``, ``"mol/dm3"``, ``"umol/L"``. A mass or an amount of
        substance takes the prefix ``k``, ``m`` or micro (``u``, or either
        ``µ`` character). An exponent may be a trailing integer
        (``m3``), a caret (``m^3``) or ``**`` (``m**3``). The display form is
        accepted too: Unicode superscripts (``m³``) and the multiplication dot
        (``g_COD·m⁻³`` == ``g_COD*m-3``).

    Returns
    -------
    Dimension or None
        The parsed dimension. ``"-"`` (or ``"1"``) is the dimensionless
        ``Dimension()``. A blank string, or any string this tolerant parser
        cannot fully consume, returns ``None`` (treated as *unknown* / skipped by
        the check) rather than raising.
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
    if s == "-":
        return DIMENSIONLESS
    dim = _parse_product(s)
    if dim is None:
        return None
    return _normalise_molarity(dim)


def _parse_product(s: str) -> Dimension | None:
    """Parse a product/quotient of unit words with ``*`` ``/`` and parentheses.

    ``*`` and juxtaposition multiply; ``/`` divides; both associate left to
    right (``a/b/c`` == ``a.b^-1.c^-1``); parentheses group. Returns ``None`` if
    any word or the bracket structure is unparseable.
    """
    toks = _lex(s)
    if toks is None:
        return None
    parser = _ProductParser(toks)
    try:
        dim = parser.parse()
    except _ParseError:
        return None
    if parser.pos != len(toks):
        return None
    return dim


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

    def parse(self) -> Dimension:
        dim = self._factor()
        while True:
            t = self._peek()
            if t == "/":
                self.pos += 1
                dim = dim / self._factor()
            elif t == "*":
                self.pos += 1
                dim = dim * self._factor()
            elif t is not None and t != ")":
                # juxtaposition, e.g. "M-1 s-1" or "(..)(..)" -> multiply
                dim = dim * self._factor()
            else:
                break
        return dim

    def _factor(self) -> Dimension:
        t = self._peek()
        if t == "(":
            self.pos += 1
            dim = self.parse()
            if self._peek() != ")":
                raise _ParseError("unbalanced parenthesis")
            self.pos += 1
            return dim
        if t is None or t in ")/*":
            raise _ParseError("expected a unit word")
        self.pos += 1
        word = _tokenize_word(t)
        if word is None:
            raise _ParseError(f"unparseable unit word {t!r}")
        return word
