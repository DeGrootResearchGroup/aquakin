"""Output symmetries whose coefficients are polynomials in the parameters.

An affine symmetry (:func:`~aquakin.core.symmetries.find_symmetries`) has
constant coefficients. Some symmetries need coefficients that depend on the
parameters: when an observable weights a conserved combination of states with
composition factors, a symmetry can trade one factor for a state along the
conservation law, at a rate set by the other factors. Such a field is
``xi_k = sum_l A_kl(p) x_l + a_k(p)`` and ``eta_j(p)``.

The conditions for a symmetry, ``V(f_i) = F(xi_i)`` and ``V(h) = 0``, never
differentiate a coefficient with respect to a parameter, so at a fixed
parameter point they are linear in the coefficients' *values* there. The
search uses that in three steps:

1. **Values.** At a random parameter point ``p*``, the null space of the
   conditions over many random states gives every symmetry's values at
   ``p*``. A basis vector that enlarges the span of the known symmetries on the
   rank test's columns marks a missing symmetry; its nonzero coordinates are
   the missing symmetry's pattern.
2. **Support.** Moving one parameter and solving again on the pattern shows
   which parameters the coefficients depend on.
3. **Polynomials.** Multiplying a symmetry by any function of the parameters
   gives a symmetry, so the denominators can be cleared. The pattern's
   coefficients are written as polynomials of rising degree in the support,
   the conditions are imposed at random points modulo two primes, the null
   space is lifted to the rationals, and each candidate is proved with
   :func:`~aquakin.core.symmetries.verify_symmetry`.

Every symmetry returned is proved exactly; the search may miss one (a degree
above ``max_degree``, a pattern the exact check cannot prove), and then the
certificate stays unproved, never wrong.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import combinations_with_replacement

import numpy as np

from aquakin.core.modular import UnluckyPointError, combine, null_space, rank, reconstruct
from aquakin.core.polynomial import Monomial
from aquakin.core.rational import RationalSystem
from aquakin.core.rational_expr import Symbol
from aquakin.core.structural_identifiability import DEFAULT_PRIME, LocalIdentifiability
from aquakin.core.symmetries import (
    SECOND_PRIME,
    Coordinate,
    IdentifiabilityCertificate,
    PolynomialSymmetry,
    Symmetry,
    SymmetryNotProvedError,
    _Ansatz,
    _component_at,
    certify,
    find_symmetries,
    verify_symmetry,
)


@dataclass(frozen=True)
class SearchLimits:
    """How far :func:`find_parametric_symmetries` searches.

    Attributes
    ----------
    max_degree : int, default 3
        The highest degree of a coefficient tried.
    max_unknowns : int, default 2000
        A degree whose ansatz has more unknowns than this is not tried.
    oversample : float, default 2.0
        Equations per unknown.
    """

    max_degree: int = 3
    max_unknowns: int = 2000
    oversample: float = 2.0


def find_parametric_symmetries(
    system: RationalSystem,
    outputs: Iterable[str],
    known: Iterable[Symmetry] = (),
    *,
    known_initial: Iterable[str] = (),
    needed: int | None = None,
    seed: int = 0,
    limits: SearchLimits | None = None,
) -> tuple[PolynomialSymmetry, ...]:
    """Output symmetries with polynomial coefficients that the known ones miss.

    Parameters
    ----------
    system : RationalSystem
        The exported reaction term.
    outputs : Iterable[str]
        The measured species and observables.
    known : Iterable[AffineSymmetry or PolynomialSymmetry], optional
        Symmetries already found; only symmetries that enlarge their span on
        the columns are searched for.
    known_initial : Iterable[str], optional
        Species whose initial state is known: no symmetry found moves one.
    needed : int, optional
        Stop once this many are found (the certificate's ``deficiency - span``).
    seed : int, default 0
        Seeds the random points.
    limits : SearchLimits, optional
        How far the search goes; the defaults of :class:`SearchLimits` if not given.

    Returns
    -------
    tuple[PolynomialSymmetry, ...]
        The proved symmetries found, each enlarging the span of ``known`` and
        of those before it; empty when there is none.

    Raises
    ------
    KeyError
        If an output is not a species or an observable of the system, or a
        known initial state is not a species.
    UnluckyPointError
        If the two primes give null spaces of different shape, or a denominator
        vanishes at a point; another seed avoids it.

    Examples
    --------
    >>> import aquakin
    >>> from aquakin.core.rational import rational_system
    >>> system = rational_system(
    ...     aquakin.load_model_from_file("tests/fixtures/nitrogen_hydrolysis.yaml"),
    ...     observables={"TKN": "[N] + iX*[X] + iI*[I]"},
    ... )
    >>> known = find_symmetries(system, ["TKN", "S"])
    >>> [s.to_text() for s in find_parametric_symmetries(system, ["TKN", "S"], known)]
    ['d[I] = -1\\nd[N] = iI']
    """
    limits = limits or SearchLimits()
    outputs = tuple(outputs)
    for o in outputs:
        system.output(o)
    fixed = set(outputs) | set(known_initial)
    for k in known_initial:
        if k not in system.states:
            raise KeyError(f"Known initial state '{k}' is not a species of '{system.model_name}'.")
    search = _Search(system, outputs, np.random.default_rng(seed), limits.oversample)
    coordinates = [("A", k, l) for k in system.states if k not in fixed for l in system.states] + [
        ("a", k) for k in system.states if k not in fixed
    ]
    coordinates += [("eta", j) for j in system.parameters]
    p_star = search.parameters()
    basis = search.solve([(c, ()) for c in coordinates], p_star, DEFAULT_PRIME)[0]
    span = _Span(search.point(p_star), DEFAULT_PRIME)
    for s in known:
        span.add(span.of_symmetry(s))
    found: list[PolynomialSymmetry] = []
    # The sparsest solutions first: a basis vector with a wide pattern is often
    # a sparse one mixed with symmetries already known.
    for v in sorted(basis, key=np.count_nonzero):
        if needed is not None and len(found) >= needed:
            break
        pattern = [c for c, value in zip(coordinates, v, strict=True) if value]
        if not span.enlarges(span.of_values(pattern, v[v != 0])):
            continue
        support = search.support(pattern, p_star)
        for degree in range(limits.max_degree + 1):
            if len(pattern) * len(_monomials(support, degree)) > limits.max_unknowns:
                break
            new = [
                s for s in search.lift(pattern, support, degree) if span.add(span.of_symmetry(s))
            ]
            if new:
                found += new
                break
    return tuple(found)


def prove_identifiability(
    system: RationalSystem,
    result: LocalIdentifiability,
    *,
    seed: int = 0,
    limits: SearchLimits | None = None,
) -> IdentifiabilityCertificate:
    """Certify the rank test's verdicts, with parametric symmetries if needed.

    Runs :func:`~aquakin.core.symmetries.find_symmetries` and
    :func:`~aquakin.core.symmetries.certify`; when the affine symmetries do not
    span the deficiency, adds what :func:`find_parametric_symmetries` finds.

    Parameters
    ----------
    system : RationalSystem
        The exported reaction term the rank test ran on.
    result : LocalIdentifiability
        The rank test's outcome.
    seed : int, default 0
        Seeds both searches.
    limits : SearchLimits, optional
        Passed to :func:`find_parametric_symmetries`.

    Returns
    -------
    IdentifiabilityCertificate
        The certificate; ``proved`` when the symmetries found span the
        deficiency.

    Examples
    --------
    >>> import aquakin
    >>> from aquakin.core.rational import rational_system
    >>> from aquakin.core.structural_identifiability import local_identifiability
    >>> system = rational_system(
    ...     aquakin.load_model_from_file("tests/fixtures/nitrogen_hydrolysis.yaml"),
    ...     observables={"TKN": "[N] + iX*[X] + iI*[I]"},
    ... )
    >>> cert = prove_identifiability(system, local_identifiability(system, ["TKN", "S"]))
    >>> cert.proved, [c for c, v in cert.identifiable.items() if v]
    (True, ['x0[S]', 'k'])
    """
    cert = certify(system, result, find_symmetries(system, result.outputs, seed=seed))
    if cert.proved:
        return cert
    extra = find_parametric_symmetries(
        system,
        result.outputs,
        cert.symmetries,
        known_initial=result.known_initial,
        needed=cert.deficiency - cert.span,
        seed=seed,
        limits=limits,
    )
    return certify(system, result, (*cert.symmetries, *extra))


class _Search:
    """Random points, and the null spaces of an ansatz's conditions at them."""

    def __init__(
        self,
        system: RationalSystem,
        outputs: tuple[str, ...],
        rng: np.random.Generator,
        oversample: float,
    ):
        self.system, self.outputs, self.rng, self.oversample = system, outputs, rng, oversample
        self.rows_per_point = len(system.states) + sum(o not in system.states for o in outputs)

    def parameters(self, q: int = DEFAULT_PRIME) -> dict[str, int]:
        return {j: int(self.rng.integers(1, q)) for j in self.system.parameters}

    def point(self, parameters: Mapping[str, int], q: int = DEFAULT_PRIME) -> dict[str, int]:
        states = {f"x0[{s}]": int(self.rng.integers(1, q)) for s in self.system.states}
        return {**states, **parameters}

    def solve(
        self,
        names: list[tuple[Coordinate, Monomial]],
        parameters: Mapping[str, int] | None,
        q: int,
    ) -> tuple[np.ndarray, list[int]]:
        """The null space of the conditions on ``names`` at random states, with
        the parameters at ``parameters`` (random at each point when ``None``)."""
        ansatz = _Ansatz(self.system, self.outputs, tuple(names))
        n_points = int(np.ceil(self.oversample * len(names) / self.rows_per_point)) + 1
        rows = [
            ansatz.rows(self.point(parameters or self.parameters(q), q), q) for _ in range(n_points)
        ]
        return null_space(np.vstack(rows), q)

    def support(self, pattern: list[Coordinate], p_star: Mapping[str, int]) -> list[str]:
        """The parameters the pattern's solutions change with, found by moving
        one parameter at a time; the states are the same at both points."""
        names = [(c, ()) for c in pattern]
        state = self.rng.bit_generator.state
        base, free = self.solve(names, p_star, DEFAULT_PRIME)
        support = []
        for j in self.system.parameters:
            moved = {**p_star, j: int(self.rng.integers(1, DEFAULT_PRIME))}
            after = self.rng.bit_generator.state
            self.rng.bit_generator.state = state
            other, other_free = self.solve(names, moved, DEFAULT_PRIME)
            self.rng.bit_generator.state = after
            if other_free != free or not np.array_equal(other, base):
                support.append(j)
        return support

    def lift(
        self, pattern: list[Coordinate], support: list[str], degree: int
    ) -> list[PolynomialSymmetry]:
        """The proved symmetries with this pattern whose coefficients are
        polynomials of at most ``degree`` in the support."""
        names = [(c, m) for c in pattern for m in _monomials(support, degree)]
        (first, free), (second, free2) = (
            self.solve(names, None, q) for q in (DEFAULT_PRIME, SECOND_PRIME)
        )
        if free != free2:
            raise UnluckyPointError(
                "the null space has different pivots modulo the two primes; change the seed."
            )
        ansatz = _Ansatz(self.system, self.outputs, tuple(names))
        out = []
        for u, v in zip(first, second, strict=True):
            lifted = [
                reconstruct(*combine([int(a), int(b)], [DEFAULT_PRIME, SECOND_PRIME]))
                for a, b in zip(u, v, strict=True)
            ]
            if any(c is None for c in lifted):
                continue
            candidate = ansatz.polynomial_symmetry(c for c in lifted if c is not None)
            try:
                verify_symmetry(self.system, self.outputs, candidate)
            except SymmetryNotProvedError:
                continue
            out.append(candidate)
        return out


def _monomials(variables: list[str], degree: int) -> list[Monomial]:
    """Every monomial of total degree at most ``degree`` in the parameters."""
    out: list[Monomial] = []
    for d in range(degree + 1):
        for combo in combinations_with_replacement(sorted(variables), d):
            out.append(tuple((Symbol("parameter", v), n) for v, n in Counter(combo).items()))
    return out


class _Span:
    """The span of symmetries' values on the columns at one point, modulo ``q``."""

    def __init__(self, point: Mapping[str, int], q: int):
        self.point, self.q = point, q
        self.states = [k[3:-1] for k in point if k.startswith("x0[")]
        self.columns = [*(f"x0[{s}]" for s in self.states), *(k for k in point if "[" not in k)]
        self.rows: list[list[int]] = []

    def of_symmetry(self, symmetry: Symmetry) -> list[int]:
        return [_component_at(symmetry, c, self.point, self.q) for c in self.columns]

    def of_values(self, pattern: list[Coordinate], values: Iterable[int]) -> list[int]:
        """A pointwise solution's values on the columns, from its coordinates."""
        q, out = self.q, dict.fromkeys(self.columns, 0)
        for (kind, *names), v in zip(pattern, values, strict=True):
            if kind == "eta":
                out[names[0]] = (out[names[0]] + int(v)) % q
            else:
                column = f"x0[{names[0]}]"
                factor = self.point[f"x0[{names[1]}]"] if kind == "A" else 1
                out[column] = (out[column] + int(v) * factor) % q
        return list(out.values())

    def enlarges(self, row: list[int]) -> bool:
        return rank(np.array([*self.rows, row]), self.q) > len(self.rows)

    def add(self, row: list[int]) -> bool:
        """Add a row if it enlarges the span; whether it did."""
        if not self.enlarges(row):
            return False
        self.rows.append(row)
        return True
