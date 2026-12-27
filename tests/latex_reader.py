r"""An independent reader of the LaTeX :meth:`~aquakin.CompiledModel.to_latex` prints.

It gives a printed formula the value a reader of the paper would work out, by
ordinary mathematical notation and nothing of how the formula was made: products
(``\cdot``, a slash, or two factors side by side) bind tighter than sums, a power
tighter than either, and ``\frac`` and ``\left( \right)`` group. It refuses what
has two readings to a mathematician: a sign straight after an operator
(``a - -b``) and a number written ``1e-12``.
"""

import math
import re

_TOKEN = re.compile(
    r"\s*(?:\\[,!])*\s*(?:"
    r"(?P<number>\d+(?:\.\d+)?)"
    r"|(?P<species>\[\\mathrm\{(?:[^{}]|\{[^{}]*\})*\}\])"
    r"|(?P<name>\\mathrm\{(?:[^{}\\]|\\_)+\}|\\mathit\{(?:[^{}\\]|\\_)+\}|[A-Za-z](?:[A-Za-z0-9]|\\_)*)"
    r"|(?P<op>\\frac|\\exp|\\ln|\\max|\\min|\\sqrt|\\cdot|\\times|\\left\(|\\right\)|[-+/^{}(),])"
    r")"
)
_CALLS = {r"\exp": math.exp, r"\ln": math.log, r"\max": max, r"\min": min}


class LatexReader:
    """The value of a printed formula.

    Parameters
    ----------
    values : dict of str to float
        The value of each name as printed: a species in its square brackets,
        without the escapes (``"[S_NO]"``), a parameter or condition by its name.
    """

    def __init__(self, values):
        self._values = values

    def value(self, text):
        self._tokens, at = [], 0
        while text[at:].strip():
            match = _TOKEN.match(text, at)
            if not match:
                raise SyntaxError(f"cannot read {text[at : at + 30]!r}")
            self._tokens.append((match.lastgroup, match[match.lastgroup]))
            at = match.end()
        self._at = 0
        result = self._sum()
        if self._at != len(self._tokens):
            raise SyntaxError(f"cannot read {self._peek()} in {text!r}")
        return result

    def _peek(self):
        return self._tokens[self._at] if self._at < len(self._tokens) else (None, None)

    def _take(self, *ops):
        kind, text = self._peek()
        if kind == "op" and text in ops:
            self._at += 1
            return text
        return None

    def _expect(self, op):
        if not self._take(op):
            raise SyntaxError(f"expected {op!r}, found {self._peek()}")

    def _sum(self):
        total = -self._product() if self._take("-") else self._product()
        while op := self._take("+", "-"):
            term = self._product()
            total = total + term if op == "+" else total - term
        return total

    def _product(self):
        total = self._power()
        while True:
            if self._take("/"):
                total /= self._power()
            elif self._take(r"\cdot", r"\times") or self._starts_a_factor():
                total *= self._power()
            else:
                return total

    def _starts_a_factor(self):
        kind, text = self._peek()
        if kind == "op":
            return text in (r"\frac", r"\sqrt", r"\left(", "(", *_CALLS)
        return kind in ("species", "name")

    def _power(self):
        base = self._atom()
        if self._take("^"):
            base **= self._group()
        return base

    def _group(self):
        self._expect("{")
        inner = self._sum()
        self._expect("}")
        return inner

    def _arguments(self, close):
        found = [self._sum()]
        while self._take(","):
            found.append(self._sum())
        self._expect(close)
        return found

    def _atom(self):
        kind, text = self._peek()
        if kind == "number":
            self._at += 1
            return float(text)
        if kind in ("species", "name"):
            self._at += 1
            return self._values[_plain(text)]
        if self._take(r"\frac"):
            top = self._group()
            return top / self._group()
        if self._take(r"\sqrt"):
            return math.sqrt(self._group())
        if call := self._take(*_CALLS):
            self._expect(r"\left(")
            return _CALLS[call](*self._arguments(r"\right)"))
        close = r"\right)" if self._take(r"\left(") else ")"
        if close == ")":
            self._expect("(")
        (inner,) = self._arguments(close)
        return inner


def _plain(text):
    """A printed name as the model writes it."""
    text = re.sub(r"\\math(?:rm|it)\{(.*)\}", r"\1", text)
    return re.sub(r"\^\{([-+])\}", r"\1", text).replace(r"\_", "_")
