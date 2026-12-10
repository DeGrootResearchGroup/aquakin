"""Local structural identifiability of an exported rational system, by an exact rank test.

A batch experiment on a model's reaction term is the system
``dx/dt = f(x, p)``, ``x(0) = x0``, with some states measured, ``y = x_S``.
A parameter (or an unknown initial state) is *locally structurally
identifiable* when, at a generic point, no other value near it gives the same
output trajectory. :func:`local_identifiability` decides this with the rank
test of Hermann--Krener and Sedoglavic: the output's Taylor coefficients at
``t = 0`` are rational functions of ``(x0, p)``, and a column of their
Jacobian is identifiable exactly when removing it lowers the generic rank.

The Taylor coefficients and their exact gradients are computed in arithmetic
modulo a prime ``q`` at a random integer point: each series coefficient of each
subexpression carries its value and gradient (a jet), and the state's series
is built one order at a time from ``x_{k+1} = f_k / (k + 1)``.

What a result proves:

- **A full-rank Jacobian is a certificate.** Reduction modulo ``q`` cannot
  raise a rank, and the rank at one point cannot exceed the generic rank, so a
  Jacobian of full column rank mod ``q`` shows the generic rank over the
  rationals is full: every parameter and unknown initial state is locally
  identifiable, deterministically (``certified``).
- **A rank deficiency is probabilistic**: the point, or the prime, may be
  special. A column reported not identifiable is so with high probability;
  :func:`aquakin.core.symmetries.certify` proves it, and with it the exact rank,
  by exhibiting transformations that leave the output unchanged.

The output derivatives are taken to order ``n + p`` (states plus parameters),
past which the observability rank cannot grow. Computing stops earlier once
the rank is full; and, when every initial state is unknown (so the columns are
all the coordinates), once one more order adds no rank, after which no later
order can (the observability chain stabilizes at its first repeat).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np

from aquakin.core.modular import UnluckyPointError, rank, residue
from aquakin.core.rational import RationalSystem
from aquakin.core.rational_expr import Const, Expr, Power, Product, Sum, Symbol, to_text

# The largest prime below 2**27. Products of two residues are below 2**54, so a
# dot product of up to 2**9 of them stays inside int64 before it is reduced.
DEFAULT_PRIME = 134217689
_MAX_TERMS = 2**63 // DEFAULT_PRIME**2


@dataclass(frozen=True)
class LocalIdentifiability:
    """The outcome of :func:`local_identifiability`.

    Attributes
    ----------
    columns : tuple[str, ...]
        What was tested: ``"x0[<species>]"`` for each unknown initial state,
        then each parameter, in the system's order.
    identifiable : dict[str, bool]
        Each column's verdict: whether removing it lowers the rank.
    rank : int
        The rank of the output-derivative Jacobian at the point.
    certified : bool
        Whether the rank is full, which proves every column locally
        identifiable (see the module docstring); otherwise the verdicts hold
        with high probability.
    order : int
        The highest output-derivative order computed.
    outputs : tuple[str, ...]
        The measured species and observables.
    known_initial : tuple[str, ...]
        The species whose initial value is known.
    prime : int
        The prime the arithmetic was done modulo.
    point : dict[str, int]
        The point, by column name and for the known initial states as
        ``"x0[<species>]"``, as residues; with the prime it reproduces the
        computation.
    """

    columns: tuple[str, ...]
    identifiable: dict[str, bool]
    rank: int
    certified: bool
    order: int
    outputs: tuple[str, ...]
    known_initial: tuple[str, ...]
    prime: int
    point: dict[str, int] = field(repr=False)

    @property
    def not_identifiable(self) -> tuple[str, ...]:
        """The columns found not identifiable, in column order."""
        return tuple(c for c in self.columns if not self.identifiable[c])


def local_identifiability(
    system: RationalSystem,
    outputs: Iterable[str],
    *,
    known_initial: Iterable[str] = (),
    seed: int = 0,
    prime: int = DEFAULT_PRIME,
) -> LocalIdentifiability:
    """Test the local structural identifiability of a batch experiment.

    Parameters
    ----------
    system : RationalSystem
        The model's reaction term (:func:`aquakin.core.rational.rational_system`).
    outputs : Iterable[str]
        The measured quantities: species, observed directly (``y = [species]``),
        or names of the system's observables.
    known_initial : Iterable[str], optional
        The species whose initial concentration is known; the others' initial
        values are unknowns tested alongside the parameters.
    seed : int, default 0
        Seeds the random point.
    prime : int, optional
        The prime modulus, at most :data:`DEFAULT_PRIME` (larger would overflow
        the int64 arithmetic). A larger prime makes an accidental rank drop
        less likely; it does not affect a certificate.

    Returns
    -------
    LocalIdentifiability
        The verdict per column, the rank, and whether it is certified.

    Raises
    ------
    KeyError
        If an output is not a species or an observable of the system, or a
        known initial state is not a species.
    ValueError
        If no output is given, ``prime`` is above :data:`DEFAULT_PRIME`, or it
        does not exceed the number of series terms, ``n + p + 1``; or if that
        number would overflow the int64 arithmetic.
    UnluckyPointError
        If a denominator vanishes modulo the prime at the point.

    Examples
    --------
    >>> import aquakin
    >>> from aquakin.core.rational import rational_system
    >>> from aquakin.core.structural_identifiability import local_identifiability
    >>> model = aquakin.load_model_from_file("tests/fixtures/simple_model.yaml")
    >>> result = local_identifiability(rational_system(model), ["A"])
    >>> result.identifiable, result.certified
    ({'x0[A]': True, 'x0[B]': False, 'A_to_B.k': True}, False)
    """
    outputs = tuple(outputs)
    known = tuple(known_initial)
    _check_names(system, outputs, known, prime)
    columns, point = _columns_and_point(system, known, seed, prime)
    jets = _Jets(system, columns, point, prime)
    rows = jets.output_rows(
        outputs,
        max_order=len(system.states) + len(system.parameters),
        stop_at_repeat=not known,
    )
    full = rank(rows.matrix, prime)
    identifiable = {
        c: rank(np.delete(rows.matrix, i, axis=1), prime) < full for i, c in enumerate(columns)
    }
    return LocalIdentifiability(
        columns=columns,
        identifiable=identifiable,
        rank=full,
        certified=full == len(columns),
        order=rows.order,
        outputs=outputs,
        known_initial=known,
        prime=prime,
        point=point,
    )


@dataclass(frozen=True)
class ObservabilityRows:
    """The outcome of :func:`observability_rows`.

    Attributes
    ----------
    columns : tuple[str, ...]
        The tested columns, as in :class:`LocalIdentifiability`.
    rows : dict[str, np.ndarray]
        For each candidate species, the gradient rows of its Taylor
        coefficients of orders ``0..order``, shape ``(order + 1, len(columns))``.
        Stacking the rows of a set of species gives the Jacobian
        :func:`local_identifiability` would build for that set as outputs.
    order : int
        The highest order computed.
    known_initial : tuple[str, ...]
        The species whose initial value is known.
    prime : int
        The prime the arithmetic was done modulo.
    point : dict[str, int]
        The point, as in :class:`LocalIdentifiability`; the same ``seed`` and
        ``prime`` give the same point there.
    """

    columns: tuple[str, ...]
    rows: dict[str, np.ndarray] = field(repr=False)
    order: int
    known_initial: tuple[str, ...]
    prime: int
    point: dict[str, int] = field(repr=False)


def observability_rows(
    system: RationalSystem,
    candidates: Iterable[str],
    *,
    known_initial: Iterable[str] = (),
    seed: int = 0,
    prime: int = DEFAULT_PRIME,
) -> ObservabilityRows:
    """The rank test's rows for every candidate output, computed once for all subsets.

    Every state's Taylor series is computed whatever is measured, so the rows of
    any set of outputs are its members' rows stacked. They are taken to the
    order at which each candidate's own rank has stopped growing; the
    observability chain of any union of candidates has then stopped too, since
    it is the sum of its members' chains. With a known initial state they are
    taken to order ``n + p`` (see :func:`local_identifiability`).

    Parameters
    ----------
    system : RationalSystem
        The exported reaction term.
    candidates : Iterable[str]
        The species and observables that might be measured.
    known_initial : Iterable[str], optional
        The species whose initial concentration is known.
    seed : int, default 0
        Seeds the random point.
    prime : int, optional
        The prime modulus, at most :data:`DEFAULT_PRIME`.

    Returns
    -------
    ObservabilityRows
        Each candidate's rows at a common point.

    Raises
    ------
    KeyError
        If a candidate is not a species or an observable of the system, or a
        known initial state is not a species.
    ValueError
        As :func:`local_identifiability`.
    UnluckyPointError
        If a denominator vanishes modulo the prime at the point.
    """
    candidates = tuple(candidates)
    known = tuple(known_initial)
    _check_names(system, candidates, known, prime)
    columns, point = _columns_and_point(system, known, seed, prime)
    jets = _Jets(system, columns, point, prime)
    max_order = len(system.states) + len(system.parameters)
    measured = {c: system.output(c) for c in candidates}
    ranks = {c: rank(jets.series_rows(measured[c], 0), prime) for c in candidates}
    growing = {c for c in candidates if ranks[c] < len(columns)}
    order = 0
    while growing and order < max_order:
        jets.advance(order)
        order += 1
        for c in sorted(growing):
            new = rank(jets.series_rows(measured[c], order), prime)
            if new == len(columns) or (new == ranks[c] and not known):
                growing.discard(c)
            ranks[c] = new
    return ObservabilityRows(
        columns=columns,
        rows={c: jets.series_rows(measured[c], order) for c in candidates},
        order=order,
        known_initial=known,
        prime=prime,
        point=point,
    )


def gradient_at(
    system: RationalSystem, expressions: Iterable[Expr], point: Mapping[str, int], prime: int
) -> np.ndarray:
    """Expressions of the system and their gradients at a point, modulo a prime.

    Parameters
    ----------
    system : RationalSystem
        The exported reaction term.
    expressions : Iterable[Expr]
        Rational expressions of its states and parameters, such as
        ``system.rhs``.
    point : Mapping[str, int]
        A residue for every ``"x0[<species>]"`` (the state) and every parameter.
    prime : int
        The prime, at most :data:`DEFAULT_PRIME`.

    Returns
    -------
    np.ndarray
        Shape ``(n_expressions, 1 + n_species + n_parameters)``: per
        expression, its value and then its derivatives with respect to each
        state and each parameter, in the system's order.

    Raises
    ------
    UnluckyPointError
        If a denominator vanishes modulo the prime at the point.
    """
    columns = tuple(f"x0[{s}]" for s in system.states) + system.parameters
    jets = _Jets(system, columns, point, prime)
    return np.array([jets.coefficient(f, 0) for f in expressions])


def _columns_and_point(
    system: RationalSystem, known: tuple[str, ...], seed: int, prime: int
) -> tuple[tuple[str, ...], dict[str, int]]:
    """The tested columns, and the random point every coordinate is evaluated at."""
    unknown = [s for s in system.states if s not in known]
    columns = tuple(f"x0[{s}]" for s in unknown) + system.parameters
    rng = np.random.default_rng(seed)
    point = {f"x0[{s}]": int(rng.integers(1, prime)) for s in system.states}
    point.update({p: int(rng.integers(1, prime)) for p in system.parameters})
    return columns, point


def _check_names(system: RationalSystem, outputs, known, prime: int) -> None:
    if not outputs:
        raise ValueError("The rank test needs at least one measured species.")
    for name in outputs:
        system.output(name)
    for name in known:
        if name not in system.states:
            raise KeyError(
                f"Known initial state '{name}' is not a species of '{system.model_name}'."
            )
    if prime > DEFAULT_PRIME:
        raise ValueError(
            f"prime {prime} is above {DEFAULT_PRIME}; the int64 arithmetic would overflow."
        )


@dataclass(frozen=True)
class _Rows:
    matrix: np.ndarray
    order: int


class _Jets:
    """Truncated Taylor series of every subexpression, each coefficient a jet.

    A series is an int64 array of shape ``(max_order + 1, 1 + m)``: row ``k``
    holds the ``t**k`` coefficient's value (column 0) and its gradient with
    respect to the ``m`` tested columns, all modulo the prime.
    """

    def __init__(self, system: RationalSystem, columns, point: Mapping[str, int], prime: int):
        self.system = system
        self.q = prime
        self.m = len(columns)
        self.size = len(system.states) + len(system.parameters) + 2
        if self.size >= prime:
            raise ValueError(
                f"prime {prime} must exceed the {self.size - 1} series terms, so that "
                "each order k is invertible modulo it."
            )
        if self.size > _MAX_TERMS:
            raise ValueError(
                f"{self.size} series terms would overflow the int64 arithmetic; the limit "
                f"is {_MAX_TERMS}."
            )
        index = {c: i for i, c in enumerate(columns)}
        self.leaf: dict[Symbol, np.ndarray] = {}
        for s in system.states:
            self.leaf[Symbol("state", s)] = self._constant(point[f"x0[{s}]"], index.get(f"x0[{s}]"))
        for p in system.parameters:
            self.leaf[Symbol("parameter", p)] = self._constant(point[p], index[p])
        self.series: dict[int, np.ndarray] = {}
        self.filled: dict[int, int] = {}
        self.partials: dict[tuple[int, int], np.ndarray] = {}
        self.keep: list[Expr] = []

    def _constant(self, value: int, column: int | None) -> np.ndarray:
        s = np.zeros((self.size, 1 + self.m), dtype=np.int64)
        s[0, 0] = value % self.q
        if column is not None:
            s[0, 1 + column] = 1
        return s

    def output_rows(self, outputs, max_order: int, *, stop_at_repeat: bool) -> _Rows:
        """The gradient rows of each output's Taylor coefficients, order by order.

        ``stop_at_repeat`` stops at the first order that adds no rank, which is
        sound when every coordinate (all initial states and parameters) is a
        column, so the rows span the full observability chain.
        """
        measured = [self.system.output(o) for o in outputs]
        rows = [self.coefficient(h, 0)[1:] for h in measured]
        current = rank(np.array(rows), self.q)
        order = 0
        while current < self.m and order < max_order:
            self.advance(order)
            order += 1
            rows += [self.coefficient(h, order)[1:] for h in measured]
            new_rank = rank(np.array(rows), self.q)
            if new_rank == current and stop_at_repeat:
                break
            current = new_rank
        return _Rows(np.array(rows), order)

    def advance(self, order: int) -> None:
        """Fill every state's ``t**(order + 1)`` coefficient, from ``x_{k+1} = f_k / (k + 1)``."""
        inverse = pow(order + 1, -1, self.q)
        new = [self.coefficient(f, order) for f in self.system.rhs]
        for s, f_k in zip(self.system.states, new, strict=True):
            self.leaf[Symbol("state", s)][order + 1] = f_k * inverse % self.q

    def series_rows(self, expr: Expr, order: int) -> np.ndarray:
        """The gradient rows of ``expr``'s Taylor coefficients ``0..order``.

        The states' series must already be filled to ``order``.
        """
        return np.array([self.coefficient(expr, k)[1:] for k in range(order + 1)])

    def coefficient(self, expr: Expr, k: int) -> np.ndarray:
        """Row ``k`` of ``expr``'s series, computing what it needs first."""
        if isinstance(expr, Symbol):
            return self.leaf[expr][k]
        key = id(expr)
        if self.filled.get(key, -1) < k:
            if key not in self.series:
                self.keep.append(expr)
                self.series[key] = np.zeros((self.size, 1 + self.m), dtype=np.int64)
                self.filled[key] = -1
            for j in range(self.filled[key] + 1, k + 1):
                self.series[key][j] = self._next(expr, j)
                self.filled[key] = j
        return self.series[key][k]

    def _next(self, expr: Expr, k: int) -> np.ndarray:
        q = self.q
        if isinstance(expr, Const):
            row = np.zeros(1 + self.m, dtype=np.int64)
            if k == 0:
                row[0] = residue(expr.value, q)
            return row
        if isinstance(expr, Sum):
            return np.sum([self.coefficient(t, k) for t in expr.terms], axis=0) % q
        if isinstance(expr, Product):
            return self._product(expr, k)
        assert isinstance(expr, Power), "every expression is a leaf, sum, product or power"
        return self._power(expr, k)

    def _full(self, expr: Expr, k: int) -> np.ndarray:
        """``expr``'s series rows ``0..k``."""
        self.coefficient(expr, k)
        return self.leaf[expr] if isinstance(expr, Symbol) else self.series[id(expr)]

    def _product(self, expr: Product, k: int) -> np.ndarray:
        """Row ``k`` of a product, through its left-folded partial products."""
        prefix = self._full(expr.factors[0], k)
        for i, factor in enumerate(expr.factors[1:-1], start=1):
            store = self.partials.setdefault(
                (id(expr), i), np.zeros((self.size, 1 + self.m), dtype=np.int64)
            )
            b = self._full(factor, k)
            store[k] = _convolve(prefix, b, k, self.q)
            prefix = store
        return _convolve(prefix, self._full(expr.factors[-1], k), k, self.q)

    def _power(self, expr: Power, k: int) -> np.ndarray:
        """Row ``k`` of ``b ** n`` by ``k b_0 u_k = sum_i ((n + 1) i - k) b_i u_{k-i}``."""
        q, n = self.q, expr.exponent
        b = self._full(expr.base, k)
        if b[0, 0] == 0:
            raise UnluckyPointError("a base of a power vanished at the point; change the seed.")
        if k == 0:
            v = int(b[0, 0])
            row = np.empty(1 + self.m, dtype=np.int64)
            row[0] = pow(v, n, q)
            row[1:] = b[0, 1:] * (n * pow(v, n - 1, q) % q) % q
            return row
        u = self.series[id(expr)]
        i = np.arange(1, k + 1)
        weights = ((n + 1) * i - k) % q
        bw = weights[:, None] * b[1 : k + 1] % q
        s = _jet_dot(bw, u[k - 1 :: -1][:k], q)
        return _jet_mul(s, _jet_inverse(k * b[0] % q, q), q)


def _jet_mul(a: np.ndarray, b: np.ndarray, q: int) -> np.ndarray:
    out = np.empty_like(a)
    out[0] = a[0] * b[0] % q
    out[1:] = (a[0] * b[1:] % q + b[0] * a[1:] % q) % q
    return out


def _jet_inverse(a: np.ndarray, q: int) -> np.ndarray:
    """``1 / a`` for a jet whose value is nonzero modulo ``q``."""
    inv = pow(int(a[0]), -1, q)
    out = np.empty_like(a)
    out[0] = inv
    out[1:] = (q - a[1:]) % q * (inv * inv % q) % q
    return out


def _jet_dot(a: np.ndarray, b: np.ndarray, q: int) -> np.ndarray:
    """``sum_i a_i * b_i`` over the rows of two jet arrays of equal length."""
    out = np.empty(a.shape[1], dtype=np.int64)
    out[0] = a[:, 0] @ b[:, 0] % q
    out[1:] = (a[:, 0] @ b[:, 1:] % q + b[:, 0] @ a[:, 1:] % q) % q
    return out


def _convolve(a: np.ndarray, b: np.ndarray, k: int, q: int) -> np.ndarray:
    """Row ``k`` of the product of two jet series: ``sum_{i<=k} a_i b_{k-i}``."""
    return _jet_dot(a[: k + 1], b[k::-1], q)


def to_structural_identifiability_jl(system: RationalSystem, outputs: Iterable[str]) -> str:
    """The batch experiment as a StructuralIdentifiability.jl ``@ODEmodel``.

    States are written ``x_<species>``, parameters ``p_<name>``, outputs
    ``y_<output>``, each with every character that is not a letter, a digit or
    an underscore replaced by ``_``; constants as exact rationals ``p//q``.

    Parameters
    ----------
    system : RationalSystem
        The exported reaction term.
    outputs : Iterable[str]
        The measured species and observables.

    Returns
    -------
    str
        Julia source defining ``ode`` and ``names``, a ``Dict`` from each
        Julia name back to the aquakin name.

    Raises
    ------
    KeyError
        If an output is not a species or an observable of the system.
    ValueError
        If two names become the same Julia name.
    """
    names = _julia_names(system)
    outputs = tuple(outputs)
    _check_names(system, outputs, (), DEFAULT_PRIME)

    def name(symbol: Symbol) -> str:
        julia = names[(symbol.kind, symbol.name)]
        return f"{julia}(t)" if symbol.kind == "state" else julia

    lines = [
        f"    {names[('state', s)]}'(t) = {to_text(f, name, rational='//')},"
        for s, f in zip(system.states, system.rhs, strict=True)
    ]
    lines += [
        f"    y_{_identifier(o)}(t) = {to_text(system.output(o), name, rational='//')},"
        for o in outputs
    ]
    lines[-1] = lines[-1].rstrip(",")
    back = ", ".join(f'"{j}" => "{n}"' for (_, n), j in names.items())
    return "\n".join(
        [
            "using StructuralIdentifiability",
            "ode = @ODEmodel(",
            *lines,
            ")",
            f"names = Dict({back})",
        ]
    )


def _identifier(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name)


def _julia_names(system: RationalSystem) -> dict[tuple[str, str], str]:
    names = {("state", s): f"x_{_identifier(s)}" for s in system.states}
    names.update({("parameter", p): f"p_{_identifier(p)}" for p in system.parameters})
    if len(set(names.values())) < len(names):
        raise ValueError("Two names of the system map to the same Julia identifier.")
    return names
