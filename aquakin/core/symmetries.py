"""Symmetries of a batch experiment, and the certificate they give the rank test.

A batch experiment is ``dx/dt = f(x, p)`` with some states measured. A vector
field ``V = sum_k xi_k d/dx_k + sum_j eta_j d/dp_j`` on states and parameters
(``eta`` depending on the parameters only) is an **output symmetry** when

- it commutes with the dynamics, ``V(f_i) = F(xi_i)`` for every state, where
  ``F = sum_k f_k d/dx_k``, so its flow carries solutions to solutions; and
- it leaves the measured states alone, ``xi_o = 0`` for every output.

Moving along its flow then changes the initial state and the parameters without
changing what is measured, so every column it moves is not identifiable.

This module works with **affine** symmetries: ``xi_k = sum_l A_kl x_l + a_k``
and ``eta_j = sum_l B_jl p_l + b_j``. They cover what the shipped models show:
translations of states no rate reads, joint scalings, and the shifts that trade
one composition factor for another.

- :func:`find_symmetries` searches for them. The conditions are linear in the
  coefficients ``A, a, B, b``; imposed at random points modulo two primes, their
  null space is lifted back to the rationals. A lifted vector is a candidate.
- :func:`verify_symmetry` proves a candidate exactly, by a sufficient condition
  checked in rational arithmetic (see its docstring).
- :func:`certify` combines proved symmetries with
  :func:`~aquakin.core.structural_identifiability.local_identifiability`. The
  rank test gives a lower bound on the generic rank of the observability
  Jacobian, ``R >= r``; every output symmetry lies in that Jacobian's null space
  at every point, so ``R <= n - s``, with ``s`` the dimension the symmetries
  span at a point. When ``s = n - r`` the two meet: the rank is ``r`` exactly,
  the symmetries span the whole null space, a column is not identifiable exactly
  when some symmetry moves it, and every other column is identifiable. Every
  verdict is then proved.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from aquakin.core.modular import (
    UnluckyPointError,
    combine,
    null_space,
    rank,
    reconstruct,
    residue,
)
from aquakin.core.polynomial import Polynomial, RationalFunction, polynomial, rational_function
from aquakin.core.rational import RationalSystem
from aquakin.core.rational_expr import Const, Expr, Power, Product, Sum, Symbol, SymbolKind, symbols
from aquakin.core.structural_identifiability import (
    DEFAULT_PRIME,
    LocalIdentifiability,
    gradient_at,
)

# A second prime below 2**27 (the largest below 2**26), for lifting.
SECOND_PRIME = 67108859


class SymmetryNotProvedError(ValueError):
    """The exact check could not prove a candidate is an output symmetry."""


@dataclass(frozen=True)
class AffineSymmetry:
    """An affine vector field on states and parameters.

    Attributes
    ----------
    state_linear : dict[str, dict[str, Fraction]]
        ``A``: for a species ``k``, its component's coefficient on each species.
    state_shift : dict[str, Fraction]
        ``a``: each species' constant term.
    parameter_linear : dict[str, dict[str, Fraction]]
        ``B``: for a parameter ``j``, its component's coefficient on each
        parameter.
    parameter_shift : dict[str, Fraction]
        ``b``: each parameter's constant term.
    """

    state_linear: dict[str, dict[str, Fraction]] = field(default_factory=dict)
    state_shift: dict[str, Fraction] = field(default_factory=dict)
    parameter_linear: dict[str, dict[str, Fraction]] = field(default_factory=dict)
    parameter_shift: dict[str, Fraction] = field(default_factory=dict)

    def moves(self, column: str) -> bool:
        """Whether the component on a column (``"x0[<species>]"`` or a parameter)
        is not identically zero."""
        if column.startswith("x0[") and column.endswith("]"):
            s = column[3:-1]
            return bool(self.state_linear.get(s)) or s in self.state_shift
        return bool(self.parameter_linear.get(column)) or column in self.parameter_shift

    def to_text(self) -> str:
        """The components, one per line, as ``d[<species>] = ...`` and ``d<parameter> = ...``.

        Examples
        --------
        >>> from fractions import Fraction
        >>> print(AffineSymmetry(state_linear={"S": {"S": Fraction(1)}},
        ...                      parameter_shift={"K": Fraction(-2)}).to_text())
        d[S] = S
        dK = -2
        """
        lines = []
        for kind, linear, shift in (
            ("state", self.state_linear, self.state_shift),
            ("parameter", self.parameter_linear, self.parameter_shift),
        ):
            for name in sorted(set(linear) | set(shift)):
                head = f"d[{name}]" if kind == "state" else f"d{name}"
                lines.append(f"{head} = {_affine_text(linear.get(name, {}), shift.get(name))}")
        return "\n".join(lines)


def _affine_text(linear: Mapping[str, Fraction], shift: Fraction | None) -> str:
    parts = []
    for name, c in sorted(linear.items()):
        if c == 1:
            parts.append(f"+ {name}")
        elif c == -1:
            parts.append(f"- {name}")
        else:
            parts.append(f"{'-' if c < 0 else '+'} {abs(c)}*{name}")
    if shift is not None:
        parts.append(f"{'-' if shift < 0 else '+'} {abs(shift)}")
    text = " ".join(parts)
    return text[2:] if text.startswith("+ ") else "-" + text[2:]


# --- the search ------------------------------------------------------------


@dataclass(frozen=True)
class _Ansatz:
    """The unknown coefficients of an affine symmetry, in a fixed order."""

    system: RationalSystem
    outputs: tuple[str, ...]
    names: tuple[tuple, ...]

    @classmethod
    def build(cls, system: RationalSystem, outputs: tuple[str, ...]) -> _Ansatz:
        """A measured species has no component; a measured observable ``h``
        adds the condition ``V(h) = 0`` instead (see :meth:`rows`)."""
        names: list[tuple] = []
        for k in system.states:
            if k not in outputs:
                names += [("A", k, l) for l in system.states] + [("a", k)]
        pairs = _shared_coefficients(system)
        names += [
            ("B", j, l) for j in system.parameters for l in system.parameters if (j, l) in pairs
        ]
        names += [("b", j) for j in system.parameters]
        return cls(system, outputs, tuple(names))

    def rows(self, point: Mapping[str, int], q: int) -> np.ndarray:
        """The conditions at one point: ``V(f_i) - F(xi_i) = 0``, one row per
        state, then ``V(h) = 0``, one row per measured observable."""
        system, index = self.system, {n: i for i, n in enumerate(self.names)}
        n = len(system.states)
        observed = [system.output(o) for o in self.outputs if o not in system.states]
        grad = gradient_at(system, (*system.rhs, *observed), point, q)
        f = grad[:n, 0]
        x = [point[f"x0[{s}]"] for s in system.states]
        p = [point[name] for name in system.parameters]
        out = np.array([self._field(g[1:], x, p, index, q) for g in grad])
        for i, si in enumerate(system.states):
            if si not in self.outputs:
                for l, sl in enumerate(system.states):
                    c = index[("A", si, sl)]
                    out[i, c] = (out[i, c] - f[l]) % q
        return out

    def _field(self, gradient, x, p, index, q: int) -> np.ndarray:
        """The coefficients of ``V(g)`` at the point, given ``g``'s gradient."""
        system = self.system
        n = len(system.states)
        row = np.zeros(len(self.names), dtype=np.int64)
        for k, sk in enumerate(system.states):
            if sk in self.outputs:
                continue
            for l, sl in enumerate(system.states):
                row[index[("A", sk, sl)]] = gradient[k] * x[l] % q
            row[index[("a", sk)]] = gradient[k]
        for j, pj in enumerate(system.parameters):
            for l, pl in enumerate(system.parameters):
                c = index.get(("B", pj, pl))
                if c is not None:
                    row[c] = gradient[n + j] * p[l] % q
            row[index[("b", pj)]] = gradient[n + j]
        return row

    def symmetry(self, values: Iterable[Fraction]) -> AffineSymmetry:
        """The symmetry whose coefficients are ``values``, in this ansatz's order."""
        sym = AffineSymmetry()
        for name, v in zip(self.names, values, strict=True):
            if v == 0:
                continue
            kind = name[0]
            if kind == "A":
                sym.state_linear.setdefault(name[1], {})[name[2]] = v
            elif kind == "a":
                sym.state_shift[name[1]] = v
            elif kind == "B":
                sym.parameter_linear.setdefault(name[1], {})[name[2]] = v
            else:
                sym.parameter_shift[name[1]] = v
        return sym


def _shared_coefficients(system: RationalSystem) -> set[tuple[str, str]]:
    """Parameter pairs that appear together in one stoichiometric coefficient.

    A parameter's component may mix in only these (and itself): a shift that
    trades one composition factor for another keeps a coefficient they share.
    """
    pairs = {(p, p) for p in system.parameters}
    for row in system.stoichiometry:
        for entry in row:
            names = [s.name for s in symbols(entry) if s.kind == "parameter"]
            pairs |= {(a, b) for a in names for b in names}
    return pairs


def find_symmetries(
    system: RationalSystem,
    outputs: Iterable[str],
    *,
    seed: int = 0,
    oversample: float = 2.0,
) -> tuple[AffineSymmetry, ...]:
    """The affine output symmetries of a batch experiment, each proved exactly.

    The conditions for an affine symmetry are linear in its coefficients. They
    are imposed at random points modulo :data:`DEFAULT_PRIME` and
    :data:`SECOND_PRIME`, about ``oversample`` times as many equations as
    unknowns; each basis vector of the null space is combined across the two
    primes, lifted to the rationals, and kept only if :func:`verify_symmetry`
    proves it.

    A parameter's component may mix in only the parameters it shares a
    stoichiometric coefficient with; a state's may mix in every state.

    Parameters
    ----------
    system : RationalSystem
        The exported reaction term.
    outputs : Iterable[str]
        The measured species and observables.
    seed : int, default 0
        Seeds the random points.
    oversample : float, default 2.0
        Equations per unknown. Too few leave spurious null vectors, which the
        exact check then rejects.

    Returns
    -------
    tuple[AffineSymmetry, ...]
        The proved symmetries, a basis of what the search found; empty when
        there is none.

    Raises
    ------
    KeyError
        If an output is not a species or an observable of the system.
    UnluckyPointError
        If the two primes give null spaces of different shape, or a denominator
        vanishes at a point; another seed avoids it.
    """
    outputs = tuple(outputs)
    for o in outputs:
        system.output(o)
    ansatz = _Ansatz.build(system, outputs)
    n_points = int(np.ceil(oversample * len(ansatz.names) / len(system.states)))
    rng = np.random.default_rng(seed)
    coordinates = [f"x0[{s}]" for s in system.states] + list(system.parameters)
    bases = []
    for q in (DEFAULT_PRIME, SECOND_PRIME):
        rows = [
            ansatz.rows({c: int(rng.integers(1, q)) for c in coordinates}, q)
            for _ in range(n_points)
        ]
        bases.append(null_space(np.vstack(rows), q))
    (first, free), (second, free2) = bases
    if free != free2:
        raise UnluckyPointError(
            "the null space has different pivots modulo the two primes; change the seed."
        )
    found = []
    for u, v in zip(first, second, strict=True):
        lifted = [
            reconstruct(*combine([int(a), int(b)], [DEFAULT_PRIME, SECOND_PRIME]))
            for a, b in zip(u, v, strict=True)
        ]
        if any(c is None for c in lifted):
            continue
        candidate = ansatz.symmetry(c for c in lifted if c is not None)
        try:
            verify_symmetry(system, outputs, candidate)
        except SymmetryNotProvedError:
            continue
        found.append(candidate)
    return tuple(found)


# --- the exact check ---------------------------------------------------------


def verify_symmetry(
    system: RationalSystem, outputs: Iterable[str], symmetry: AffineSymmetry
) -> None:
    """Prove that an affine vector field is an output symmetry, or say why not.

    The right-hand side is ``f_i = sum_r S_ri(p) r_r(x, p)``. The check is a
    sufficient condition, every step exact:

    1. Every measured state has a zero component, and every measured
       observable ``h`` has ``V(h)`` identically zero.
    2. On the symbols a rate reads, the field is a pure scaling
       (``xi_s = a_s s``, ``eta_p = b_p p``), and the rate is weighted
       homogeneous for those weights: every sum in it adds terms of one weight.
       Euler's identity then gives ``V(r_r) = w_r r_r`` exactly.
    3. No stoichiometric coefficient reads a state, and for every reaction ``r``
       and state ``i``, ``V(S_ri) + w_r S_ri - sum_l A_il S_rl`` is identically
       zero as a rational function of the parameters.

    Together these give ``V(f_i) = sum_r (V(S_ri) + w_r S_ri) r_r
    = sum_l A_il f_l = F(xi_i)``.

    Parameters
    ----------
    system : RationalSystem
        The exported reaction term.
    outputs : Iterable[str]
        The measured species and observables.
    symmetry : AffineSymmetry
        The candidate.

    Raises
    ------
    KeyError
        If the symmetry names a species or parameter the system does not
        have, or an output is not a species or an observable of it.
    SymmetryNotProvedError
        If a step fails; the message names the step and where.
    """
    _check_symmetry_names(system, symmetry, outputs)
    eta = _parameter_components(symmetry)
    for o in outputs:
        if o in system.states:
            if symmetry.moves(f"x0[{o}]"):
                raise SymmetryNotProvedError(f"it moves the measured state '{o}'.")
        elif not _derivative(
            rational_function(system.output(o)), {**_state_components(symmetry), **eta}
        ).is_zero():
            raise SymmetryNotProvedError(f"it changes the measured observable '{o}'.")
    for reaction, rate, row in zip(
        system.reaction_names, system.rates, system.stoichiometry, strict=True
    ):
        weight = _homogeneous_weight(rate, _scaling_weights(rate, symmetry, reaction), reaction)
        entries = [rational_function(e) for e in row]
        for i, s_i in enumerate(system.states):
            if any(v.kind == "state" for v in entries[i].variables()):
                raise SymmetryNotProvedError(
                    f"the coefficient of '{s_i}' in reaction '{reaction}' reads a state."
                )
            residual = _derivative(entries[i], eta)
            residual = residual + polynomial(Polynomial.constant(weight)) * entries[i]
            for l, c in symmetry.state_linear.get(s_i, {}).items():
                residual = (
                    residual - polynomial(Polynomial.constant(c)) * entries[system.states.index(l)]
                )
            if not residual.is_zero():
                raise SymmetryNotProvedError(
                    f"the stoichiometric identity fails for '{s_i}' in reaction '{reaction}'."
                )


def _check_symmetry_names(system: RationalSystem, symmetry: AffineSymmetry, outputs) -> None:
    states, params = set(system.states), set(system.parameters)
    for k, row in symmetry.state_linear.items():
        for name in (k, *row):
            if name not in states:
                raise KeyError(f"'{name}' is not a species of '{system.model_name}'.")
    for name in symmetry.state_shift:
        if name not in states:
            raise KeyError(f"'{name}' is not a species of '{system.model_name}'.")
    for name in outputs:
        system.output(name)
    for j, row in symmetry.parameter_linear.items():
        for name in (j, *row):
            if name not in params:
                raise KeyError(f"'{name}' is not a parameter of '{system.model_name}'.")
    for name in symmetry.parameter_shift:
        if name not in params:
            raise KeyError(f"'{name}' is not a parameter of '{system.model_name}'.")


def _parameter_components(symmetry: AffineSymmetry) -> dict[Symbol, Polynomial]:
    """Each parameter's component ``eta_j`` as a polynomial."""
    return _components(symmetry.parameter_linear, symmetry.parameter_shift, "parameter")


def _state_components(symmetry: AffineSymmetry) -> dict[Symbol, Polynomial]:
    """Each state's component ``xi_k`` as a polynomial."""
    return _components(symmetry.state_linear, symmetry.state_shift, "state")


def _components(
    linear: Mapping[str, Mapping[str, Fraction]], shift: Mapping[str, Fraction], kind: SymbolKind
) -> dict[Symbol, Polynomial]:
    out: dict[Symbol, Polynomial] = {}
    for k in set(linear) | set(shift):
        poly = Polynomial.constant(shift.get(k, Fraction(0)))
        for l, c in linear.get(k, {}).items():
            poly = poly + Polynomial.constant(c) * Polynomial.variable(Symbol(kind, l))
        out[Symbol(kind, k)] = poly
    return out


def _derivative(f: RationalFunction, eta: Mapping[Symbol, Polynomial]) -> RationalFunction:
    """``sum_v eta_v df/dv`` over the symbols ``eta`` gives a component for."""
    out = polynomial(Polynomial())
    for v in f.variables():
        if v in eta:
            out = out + polynomial(eta[v]) * f.derivative(v)
    return out


def _scaling_weights(rate: Expr, symmetry: AffineSymmetry, reaction: str) -> dict[Symbol, Fraction]:
    """The scaling weight of each symbol a rate reads; refuse any other kind of component."""
    weights: dict[Symbol, Fraction] = {}
    for s in symbols(rate):
        if s.kind == "state":
            linear, shift = symmetry.state_linear.get(s.name, {}), symmetry.state_shift.get(s.name)
        else:
            linear = symmetry.parameter_linear.get(s.name, {})
            shift = symmetry.parameter_shift.get(s.name)
        if shift is not None or set(linear) - {s.name}:
            raise SymmetryNotProvedError(
                f"on '{s.name}', which reaction '{reaction}' reads, it is not a scaling."
            )
        weights[s] = linear.get(s.name, Fraction(0))
    return weights


def _homogeneous_weight(expr: Expr, weights: Mapping[Symbol, Fraction], reaction: str) -> Fraction:
    """The weight of a weighted-homogeneous expression; refuse one that is not."""
    if isinstance(expr, Const):
        return Fraction(0)
    if isinstance(expr, Symbol):
        return weights.get(expr, Fraction(0))
    if isinstance(expr, Product):
        return sum((_homogeneous_weight(f, weights, reaction) for f in expr.factors), Fraction(0))
    if isinstance(expr, Power):
        return expr.exponent * _homogeneous_weight(expr.base, weights, reaction)
    assert isinstance(expr, Sum), "every expression is a leaf, sum, product or power"
    found = {_homogeneous_weight(t, weights, reaction) for t in expr.terms}
    if len(found) > 1:
        raise SymmetryNotProvedError(f"the rate of reaction '{reaction}' is not homogeneous.")
    return found.pop()


# --- the certificate ---------------------------------------------------------


@dataclass(frozen=True)
class IdentifiabilityCertificate:
    """The outcome of :func:`certify`.

    Attributes
    ----------
    columns : tuple[str, ...]
        The rank test's columns.
    rank : int
        The rank test's rank, a lower bound on the generic rank.
    deficiency : int
        ``len(columns) - rank``.
    span : int
        The dimension the symmetries span on the columns at the rank test's
        point, a lower bound on the null space's.
    proved : bool
        Whether ``span == deficiency``: the generic rank is then exactly
        ``rank`` and every verdict in ``identifiable`` is proved.
    identifiable : dict[str, bool]
        Each column's verdict from the symmetries: not identifiable when one
        moves it. A ``False`` is always proved (``witness`` names the
        symmetry); a ``True`` is proved when ``proved`` is.
    witness : dict[str, int]
        For each column found not identifiable, the index in ``symmetries`` of
        a symmetry that moves it.
    agrees : bool
        Whether ``identifiable`` matches the rank test's verdicts.
    symmetries : tuple[AffineSymmetry, ...]
        The proved symmetries used, those that leave every known initial state
        alone.
    """

    columns: tuple[str, ...]
    rank: int
    deficiency: int
    span: int
    proved: bool
    identifiable: dict[str, bool]
    witness: dict[str, int]
    agrees: bool
    symmetries: tuple[AffineSymmetry, ...]


def certify(
    system: RationalSystem,
    result: LocalIdentifiability,
    symmetries: Iterable[AffineSymmetry],
) -> IdentifiabilityCertificate:
    """Prove the rank test's verdicts with output symmetries.

    Each symmetry is first proved with :func:`verify_symmetry`. One that moves
    a known initial state does not apply to the experiment and is left out.

    Parameters
    ----------
    system : RationalSystem
        The exported reaction term the rank test ran on.
    result : LocalIdentifiability
        The rank test's outcome.
    symmetries : Iterable[AffineSymmetry]
        Candidate symmetries, e.g. from :func:`find_symmetries`.

    Returns
    -------
    IdentifiabilityCertificate
        The verdicts, and whether they are all proved.

    Raises
    ------
    SymmetryNotProvedError
        If a symmetry cannot be proved.

    Examples
    --------
    >>> import aquakin
    >>> from aquakin.core.rational import rational_system
    >>> from aquakin.core.structural_identifiability import local_identifiability
    >>> system = rational_system(aquakin.load_model_from_file("tests/fixtures/simple_model.yaml"))
    >>> result = local_identifiability(system, ["A"])
    >>> cert = certify(system, result, find_symmetries(system, ["A"]))
    >>> cert.proved, cert.identifiable
    (True, {'x0[A]': True, 'x0[B]': False, 'A_to_B.k': True})
    """
    candidates = tuple(symmetries)
    for s in candidates:
        verify_symmetry(system, result.outputs, s)
    used = tuple(
        s for s in candidates if not any(s.moves(f"x0[{k}]") for k in result.known_initial)
    )
    q, columns = result.prime, result.columns
    values = np.array([[_component_at(s, c, result.point, q) for c in columns] for s in used])
    span = rank(values, q) if used else 0
    deficiency = len(columns) - result.rank
    witness = {}
    for c in columns:
        for i, s in enumerate(used):
            if s.moves(c):
                witness[c] = i
                break
    identifiable = {c: c not in witness for c in columns}
    return IdentifiabilityCertificate(
        columns=columns,
        rank=result.rank,
        deficiency=deficiency,
        span=span,
        proved=span == deficiency,
        identifiable=identifiable,
        witness=witness,
        agrees=identifiable == result.identifiable,
        symmetries=used,
    )


def _component_at(symmetry: AffineSymmetry, column: str, point: Mapping[str, int], q: int) -> int:
    """A symmetry's component on a column at the point, modulo ``q``."""
    if column.startswith("x0[") and column.endswith("]"):
        name = column[3:-1]
        linear = symmetry.state_linear.get(name, {})
        shift = symmetry.state_shift.get(name, Fraction(0))
        value = residue(shift, q)
        for l, c in linear.items():
            value += residue(c, q) * point[f"x0[{l}]"] % q
        return value % q
    linear = symmetry.parameter_linear.get(column, {})
    value = residue(symmetry.parameter_shift.get(column, Fraction(0)), q)
    for l, c in linear.items():
        value += residue(c, q) * point[l] % q
    return value % q
