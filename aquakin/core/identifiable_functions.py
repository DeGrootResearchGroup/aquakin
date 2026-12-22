"""What a batch experiment determines when some parameters are not identifiable.

When the output symmetries of :func:`~aquakin.core.symmetries.certify` span the
rank test's deficiency, a function of the parameters and initial states is
locally identifiable exactly when every symmetry leaves it unchanged,
``V(phi) = 0``. :func:`identifiable_functions` finds such functions and proves
the set complete:

1. **Semi-invariants.** A polynomial ``a`` with ``V_i(a) = c_i a`` for every
   symmetry ``V_i`` and constants ``c_i`` (its *character*). An affine field
   maps the polynomials of degree at most ``d`` to themselves, so they are the
   common eigenvectors of the fields' matrices on that space, found modulo a
   prime and lifted to the rationals. Each is proved exactly.
2. **Invariants.** A product ``prod a_k^e_k`` whose characters cancel,
   ``sum e_k c_k = 0``, is an invariant: ``V(phi) / phi = sum e_k c_k``. Ratios
   and products of two semi-invariants are tried, simplest first.
3. **Completeness.** Every identifiable function's gradient lies in the
   annihilator of the symmetries, of dimension ``rank``. Invariants whose
   gradients reach that rank at a point therefore determine every identifiable
   function locally. Reduction modulo a prime and evaluation at a point can
   only lower a rank, so reaching it is a proof.

A column no symmetry moves is identifiable by itself, and is listed as such,
when the certificate is proved. Without a proof the symmetries found may miss
some, so neither an unmoved column nor an invariant is known to be
identifiable, and none is listed.

:func:`reparameterize` gives a model whose every column is identifiable: it
fixes one coordinate per symmetry (a parameter at a chosen value, or an initial
state taken as known) such that the symmetries move the fixed coordinates
independently. Every orbit of the symmetries then meets the fixed values, so
the reduced model reproduces every output of the full one, and the rank test
on it certifies the rest identifiable when its rank is full. The remaining
parameters then estimate the identifiable functions, evaluated where the
fixed coordinates take their values.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, combinations_with_replacement

import numpy as np

from aquakin.core.modular import UnluckyPointError, null_space, rank, reconstruct, row_echelon
from aquakin.core.polynomial import Monomial, Polynomial, RationalFunction
from aquakin.core.rational import RationalSystem, fix_parameters
from aquakin.core.rational_expr import Symbol
from aquakin.core.structural_identifiability import (
    DEFAULT_PRIME,
    LocalIdentifiability,
    local_identifiability,
)
from aquakin.core.symmetries import IdentifiabilityCertificate, _component_at


def _spell(v: Symbol) -> str:
    return f"x0[{v.name}]" if v.kind == "state" else v.name


def _column_symbol(column: str) -> Symbol:
    if column.startswith("x0[") and column.endswith("]"):
        return Symbol("state", column[3:-1])
    return Symbol("parameter", column)


@dataclass(frozen=True)
class IdentifiableFunction:
    """A product of powers of polynomials that every symmetry leaves unchanged.

    Attributes
    ----------
    factors : tuple[tuple[Polynomial, int], ...]
        Each polynomial, in the initial states (as state symbols) and the
        parameters, with its nonzero exponent.
    """

    factors: tuple[tuple[Polynomial, int], ...]

    def rational_function(self) -> RationalFunction:
        """The function as a numerator over a denominator."""
        numerator, denominator = Polynomial.constant(1), Polynomial.constant(1)
        for a, e in self.factors:
            for _ in range(abs(e)):
                if e > 0:
                    numerator = numerator * a
                else:
                    denominator = denominator * a
        return RationalFunction(numerator, denominator)

    def to_text(self) -> str:
        """The function as text, an initial state written ``x0[<species>]``.

        Examples
        --------
        >>> from aquakin.core.rational_expr import Symbol
        >>> k, f = (Polynomial.variable(Symbol("parameter", p)) for p in ("k", "f"))
        >>> X = Polynomial.variable(Symbol("state", "X"))
        >>> IdentifiableFunction(((k, 1), (Polynomial.constant(1) - f, 1), (X, -2))).to_text()
        'k*(1 - f)/x0[X]**2'
        """

        def factor(a: Polynomial, e: int) -> str:
            text = a.to_text(_spell)
            constant = a.terms.get((), Fraction(0))
            if text.startswith("-") and constant > 0:
                # a positive constant before negative terms reads as 1 - f
                rest = (a - Polynomial.constant(constant)).to_text(_spell)
                text = f"{constant} - {rest[1:]}"
            if len(a.terms) > 1 and (len(self.factors) > 1 or e != 1):
                text = f"({text})"
            return text if abs(e) == 1 else f"{text}**{abs(e)}"

        top = [factor(a, e) for a, e in self.factors if e > 0]
        bottom = [factor(a, e) for a, e in self.factors if e < 0]
        text = "*".join(top) or "1"
        if bottom:
            text += "/" + "/".join(bottom)
        return text


@dataclass(frozen=True)
class IdentifiableFunctions:
    """The outcome of :func:`identifiable_functions`.

    Attributes
    ----------
    columns : tuple[str, ...]
        The rank test's columns.
    rank : int
        The rank test's rank: the number of independent identifiable
        functions.
    identifiable : tuple[str, ...]
        The columns no symmetry moves, each identifiable by itself. Empty when
        the certificate is not proved: a symmetry not found could move any of
        them.
    functions : tuple[IdentifiableFunction, ...]
        Further identifiable functions of the columns the symmetries move,
        each proved invariant. Empty when the certificate is not proved, since
        an invariant of only some of the symmetries need not be identifiable.
    complete : bool
        Whether ``identifiable`` and ``functions`` are ``rank`` independent
        functions and the certificate is proved: every identifiable function
        is then locally a function of them.
    """

    columns: tuple[str, ...]
    rank: int
    identifiable: tuple[str, ...]
    functions: tuple[IdentifiableFunction, ...]
    complete: bool


def identifiable_functions(
    system: RationalSystem,
    certificate: IdentifiabilityCertificate,
    *,
    max_degree: int = 2,
    seed: int = 0,
) -> IdentifiableFunctions:
    """The identifiable functions of the parameters and initial states.

    Parameters
    ----------
    system : RationalSystem
        The exported reaction term the certificate is for.
    certificate : IdentifiabilityCertificate
        From :func:`~aquakin.core.symmetries.certify`; its symmetries must be
        affine in the states and parameters.
    max_degree : int, default 2
        The highest degree of a semi-invariant searched for.
    seed : int, default 0
        Seeds the point at which the gradients are compared.

    Returns
    -------
    IdentifiableFunctions
        The columns identifiable by themselves, further identifiable
        functions, and whether together they are complete. Both are empty when
        ``certificate.proved`` is false.

    Raises
    ------
    ValueError
        If a symmetry has a component of degree above one.

    Examples
    --------
    >>> import aquakin
    >>> from aquakin.core.rational import rational_system
    >>> from aquakin.core.parametric_symmetries import prove_identifiability
    >>> from aquakin.core.structural_identifiability import local_identifiability
    >>> system = rational_system(
    ...     aquakin.load_model_from_file("tests/fixtures/dynamic_stoich_model.yaml"))
    >>> cert = prove_identifiability(system, local_identifiability(system, ["S"]))
    >>> found = identifiable_functions(system, cert)
    >>> found.identifiable, [f.to_text() for f in found.functions], found.complete
    (('x0[S]', 'mu'), ['Y/x0[X]'], True)
    """
    fields = [s.components() for s in certificate.symmetries]
    for field in fields:
        for target, component in field.items():
            if _degree(component) > 1:
                raise ValueError(
                    f"The component on '{_spell(target)}' has degree {_degree(component)}; "
                    "identifiable functions are found for affine symmetries only."
                )
    if not certificate.proved:
        return IdentifiableFunctions(
            columns=certificate.columns,
            rank=certificate.rank,
            identifiable=(),
            functions=(),
            complete=False,
        )
    columns = [_column_symbol(c) for c in certificate.columns]
    moved = {v for field in fields for v in field}
    still = tuple(c for c, v in zip(certificate.columns, columns, strict=True) if v not in moved)
    variables = sorted(
        moved | {v for field in fields for c in field.values() for v in c.variables()},
        key=lambda v: (v.kind, v.name),
    )
    q = DEFAULT_PRIME
    rng = np.random.default_rng(seed)
    point = {v: int(rng.integers(1, q)) for v in {*variables, *columns}}
    span = _Gradients(columns, point, q)
    for v in columns:
        if v not in moved:
            span.add(((Polynomial.variable(v), 1),))
    found: list[IdentifiableFunction] = []
    if moved:
        atoms = _semi_invariants(fields, variables, max_degree, q)
        for factors in _candidates(atoms):
            if span.size >= certificate.rank:
                break
            if span.add(factors):
                found.append(IdentifiableFunction(factors))
    return IdentifiableFunctions(
        columns=certificate.columns,
        rank=certificate.rank,
        identifiable=still,
        functions=tuple(found),
        complete=span.size == certificate.rank,
    )


def _degree(p: Polynomial) -> int:
    return max((sum(n for _, n in m) for m in p.terms), default=0)


def _apply(field: Mapping[Symbol, Polynomial], a: Polynomial) -> Polynomial:
    """``V(a)`` for the field's components."""
    out = Polynomial()
    for v in a.variables():
        if v in field:
            out = out + field[v] * a.derivative(v)
    return out


def _semi_invariants(
    fields: list[dict[Symbol, Polynomial]], variables: list[Symbol], degree: int, q: int
) -> list[tuple[Polynomial, tuple[int, ...]]]:
    """Polynomials of degree at most ``degree`` with ``V_i(a) = c_i a`` for
    every field, each proved exactly, with their characters."""
    basis: list[Monomial] = []
    for d in range(degree + 1):
        for combo in combinations_with_replacement(variables, d):
            powers: dict[Symbol, int] = {}
            for v in combo:
                powers[v] = powers.get(v, 0) + 1
            basis.append(
                tuple(sorted(powers.items(), key=lambda item: (item[0].kind, item[0].name)))
            )
    index = {m: i for i, m in enumerate(basis)}
    matrices = []
    for field in fields:
        matrix = np.zeros((len(basis), len(basis)), dtype=np.int64)
        for j, m in enumerate(basis):
            for term, c in _apply(field, Polynomial({m: Fraction(1)})).terms.items():
                matrix[index[term], j] = c.numerator % q * pow(c.denominator, -1, q) % q
        matrices.append(matrix)
    spaces = [(np.eye(len(basis), dtype=np.int64), ())]
    for matrix in matrices:
        split = []
        for space, characters in spaces:
            image = matrix @ space.T % q
            for c in range(-2 * degree, 2 * degree + 1):
                kernel, _ = null_space((image - c * space.T) % q, q)
                if len(kernel):
                    split.append((kernel @ space % q, (*characters, c)))
        spaces = split
    atoms = []
    for space, characters in spaces:
        reduced, pivots = row_echelon(space, q)
        for row in reduced[: len(pivots)]:
            a = _lift(row, basis, q)
            if a is None or not a.variables():
                continue
            if all(
                _apply(field, a) == Polynomial.constant(c) * a
                for field, c in zip(fields, characters, strict=True)
            ):
                atoms.append((_signed(a), characters))
    return atoms


def _lift(row: np.ndarray, basis: list[Monomial], q: int) -> Polynomial | None:
    terms = {}
    for m, value in zip(basis, row, strict=True):
        if value:
            c = reconstruct(int(value), q)
            if c is None:
                return None
            terms[m] = c
    return Polynomial(terms)


def _signed(a: Polynomial) -> Polynomial:
    """``a`` or ``-a``: the constant term positive if there is one (``1 - f``),
    else the leading term."""
    constant = a.terms.get((), Fraction(0))
    if constant:
        return -a if constant < 0 else a
    return -a if a.to_text().startswith("-") else a


def _candidates(
    atoms: list[tuple[Polynomial, tuple[int, ...]]],
) -> Iterable[tuple[tuple[Polynomial, int], ...]]:
    """Invariants from one or two semi-invariants, simplest first: factors of
    low degree before high (``KX*(1 - fSI)`` before ``KX - KX*fSI``), then
    fewer terms."""
    out = []
    for a, c in atoms:
        if not any(c):
            out.append(((a, 1),))
    for (a, ca), (b, cb) in combinations(atoms, 2):
        exponents = _cancelling(ca, cb)
        if exponents is not None:
            out.append(((a, exponents[0]), (b, exponents[1])))

    def cost(factors: tuple[tuple[Polynomial, int], ...]) -> tuple:
        return (
            max(_degree(a) for a, _ in factors),
            sum(_degree(a) * abs(e) for a, e in factors),
            sum(len(a.terms) for a, _ in factors),
            IdentifiableFunction(factors).to_text(),
        )

    return sorted(out, key=cost)


def _cancelling(ca: tuple[int, ...], cb: tuple[int, ...]) -> tuple[int, int] | None:
    """The smallest exponents ``(m, n)``, ``m > 0``, with ``m ca + n cb = 0``,
    when the characters are parallel and neither is zero."""
    if not any(ca) or not any(cb):
        return None
    ratio = {Fraction(x, y) for x, y in zip(ca, cb, strict=True) if x or y if y}
    if len(ratio) != 1 or any(x and not y for x, y in zip(ca, cb, strict=True)):
        return None
    t = ratio.pop()
    return t.denominator, -t.numerator


class _Gradients:
    """The span of functions' gradients on the columns at one point, modulo ``q``."""

    def __init__(self, columns: list[Symbol], point: Mapping[Symbol, int], q: int):
        self.columns, self.point, self.q = columns, point, q
        self.rows: list[list[int]] = []

    @property
    def size(self) -> int:
        return len(self.rows)

    def add(self, factors: tuple[tuple[Polynomial, int], ...]) -> bool:
        """Add the gradient of ``prod a^e`` if it enlarges the span; whether it did.

        ``d log(phi) = sum e da / a``, which spans what ``d phi`` does."""
        q = self.q
        row = []
        for v in self.columns:
            total = 0
            for a, e in factors:
                value = a.residue(self.point, q)
                if value == 0:
                    raise UnluckyPointError("a factor vanishes at the point; change the seed.")
                slope = a.derivative(v).residue(self.point, q)
                total = (total + e * slope * pow(value, -1, q)) % q
            row.append(total)
        if rank(np.array([*self.rows, row]), q) == len(self.rows):
            return False
        self.rows.append(row)
        return True


@dataclass(frozen=True)
class Reparameterization:
    """The outcome of :func:`reparameterize`.

    Attributes
    ----------
    fixed : tuple[str, ...]
        The columns fixed, one per symmetry: parameters held at ``values``
        and initial states taken as known.
    values : dict[str, Fraction]
        The values of the fixed parameters.
    system : RationalSystem
        The reaction term with those parameters fixed.
    result : LocalIdentifiability
        The rank test on ``system``, with the fixed initial states known.
    certified : bool
        Whether that rank is full: every remaining column is then proved
        identifiable.
    """

    fixed: tuple[str, ...]
    values: dict[str, Fraction]
    system: RationalSystem
    result: LocalIdentifiability
    certified: bool


def reparameterize(
    system: RationalSystem,
    result: LocalIdentifiability,
    certificate: IdentifiabilityCertificate,
    values: Mapping[str, Fraction],
    *,
    prefer: Iterable[str] = (),
    seed: int = 0,
) -> Reparameterization:
    """An identifiable model: fix one coordinate per symmetry, test the rest.

    The columns are tried in order, ``prefer`` first and then the columns the
    certificate finds not identifiable; a column is fixed when the symmetries
    move it independently of those already fixed. An initial state can always
    be fixed (taken as known); a parameter only when ``values`` gives it a
    value.

    Parameters
    ----------
    system : RationalSystem
        The exported reaction term.
    result : LocalIdentifiability
        The rank test on it, for the outputs and the known initial states.
    certificate : IdentifiabilityCertificate
        The proved certificate for ``result``.
    values : Mapping[str, Fraction]
        A value for each parameter that may be fixed, such as its literature
        value.
    prefer : Iterable[str], optional
        Columns to fix first, where they qualify.
    seed : int, default 0
        Seeds the rank test of the reduced model.

    Returns
    -------
    Reparameterization
        The columns fixed, the reduced system and its rank test.

    Raises
    ------
    ValueError
        If the certificate is not proved, or the qualifying columns are too
        few to fix one per symmetry (give values for more parameters).
    KeyError
        If a preferred column is not a column of the certificate.

    Examples
    --------
    >>> import aquakin
    >>> from fractions import Fraction
    >>> from aquakin.core.rational import rational_system
    >>> from aquakin.core.parametric_symmetries import prove_identifiability
    >>> system = rational_system(
    ...     aquakin.load_model_from_file("tests/fixtures/dynamic_stoich_model.yaml"))
    >>> result = local_identifiability(system, ["S"])
    >>> cert = prove_identifiability(system, result)
    >>> reduced = reparameterize(system, result, cert, {"Y": Fraction(1, 2)}, prefer=["Y"])
    >>> reduced.fixed, reduced.result.columns, reduced.certified
    (('Y',), ('x0[S]', 'x0[X]', 'mu'), True)
    """
    if not certificate.proved:
        raise ValueError("Reparameterizing needs a proved certificate; this one is not proved.")
    prefer = tuple(prefer)
    for c in prefer:
        if c not in certificate.columns:
            raise KeyError(f"'{c}' is not a column of the certificate.")
    moved = [c for c in certificate.columns if not certificate.identifiable[c]]
    order = [*prefer, *(c for c in moved if c not in prefer)]
    q, fixed, chosen = result.prime, [], np.zeros((len(certificate.symmetries), 0), dtype=np.int64)
    for c in order:
        if len(fixed) == certificate.deficiency:
            break
        if c in fixed or not (c.startswith("x0[") or c in values):
            continue
        column = [[_component_at(s, c, result.point, q)] for s in certificate.symmetries]
        trial = np.hstack([chosen, np.array(column, dtype=np.int64).reshape(-1, 1)])
        if rank(trial, q) > len(fixed):
            fixed.append(c)
            chosen = trial
    if len(fixed) < certificate.deficiency:
        raise ValueError(
            f"Only {len(fixed)} of the {certificate.deficiency} coordinates to fix qualify; "
            "give values for more of the parameters the certificate finds not identifiable."
        )
    held = {c: Fraction(values[c]) for c in fixed if not c.startswith("x0[")}
    reduced = fix_parameters(system, held)
    known = (*result.known_initial, *(c[3:-1] for c in fixed if c.startswith("x0[")))
    test = local_identifiability(reduced, result.outputs, known_initial=known, seed=seed)
    return Reparameterization(
        fixed=tuple(fixed), values=held, system=reduced, result=test, certified=test.certified
    )
