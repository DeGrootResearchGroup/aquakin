"""Evaluating GitHub Actions ``${{ }}`` expressions in tests of the workflow.

The subset of GitHub's expression syntax ``.github/workflows/ci.yml`` uses
(``==``, ``!=``, ``&&``, ``||``, ``!``, parentheses, ``always()``,
``contains(...)``), evaluated against a context the test supplies. As GitHub
does, an event property the context does not carry reads as null, and a
``needs.<job>.outputs`` value as empty. Any other term raises ``ValueError``,
rather than being guessed.
"""

import re

_TOKEN = re.compile(
    r"\s*(?:(?P<str>'[^']*')|(?P<op>==|!=|&&|\|\||!|\(|\)|,)"
    r"|(?P<name>[A-Za-z_][\w.\-*]*(?:\(\))?))"
)

def _tokens(expr):
    pos, out = 0, []
    expr = expr.strip()
    if expr.startswith("${{") and expr.endswith("}}"):
        expr = expr[3:-2]
    while pos < len(expr.rstrip()):
        m = _TOKEN.match(expr, pos)
        if not m:
            raise ValueError(f"cannot read {expr[pos:]!r} in {expr!r}")
        out.append(next((k, v) for k, v in m.groupdict().items() if v is not None))
        pos = m.end()
    return out


def evaluate(expr, context):
    """The value of a GitHub ``if:`` expression in ``context`` (bool or str)."""
    toks = _tokens(expr)
    i = 0

    def peek():
        return toks[i] if i < len(toks) else (None, None)

    def take(expected=None):
        nonlocal i
        tok = toks[i]
        if expected is not None and tok[1] != expected:
            raise ValueError(f"expected {expected!r}, got {tok[1]!r} in {expr!r}")
        i += 1
        return tok

    def atom():
        kind, val = take()
        if val == "(":
            v = disjunction()
            take(")")
            return v
        if val == "!":
            return not atom()
        if kind == "str":
            return val[1:-1]
        if kind == "name" and val.startswith("github.event.") and val not in context:
            return None  # an event property the context lacks: null, as in GitHub
        if kind == "name" and val.startswith("needs.") and ".outputs." in val:
            return ""  # a skipped job's outputs, as on a queue event: empty
        if val == "always()":
            return True
        if val == "contains":
            take("(")
            haystack = disjunction()
            take(",")
            needle = disjunction()
            take(")")
            return haystack is not None and needle in haystack
        if kind == "name" and val in context:
            return context[val]
        raise ValueError(f"unknown term {val!r} in {expr!r}")

    def comparison():
        left = atom()
        while peek()[1] in ("==", "!="):
            op = take()[1]
            right = atom()
            left = (left == right) if op == "==" else (left != right)
        return left

    def conjunction():
        v = comparison()
        while peek()[1] == "&&":
            take()
            rhs = comparison()
            v = v and rhs
        return v

    def disjunction():
        v = conjunction()
        while peek()[1] == "||":
            take()
            rhs = conjunction()
            v = v or rhs
        return v

    value = disjunction()
    if i != len(toks):
        raise ValueError(f"unread tokens {toks[i:]} in {expr!r}")
    return value
