"""Exact linear algebra modulo a prime, and the way back to the rationals.

The rank test and the symmetry search both reduce a problem over the rationals
to one modulo a prime ``q``: every number is a residue in ``[0, q)`` held in an
int64 array, products are reduced at once, and a nonzero residue is inverted
by Fermat's little theorem. A result found modulo primes is lifted back to the
rationals by the Chinese remainder theorem and rational reconstruction, and
must then be checked exactly: a lifted value is only a candidate.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from math import isqrt

import numpy as np


class UnluckyPointError(ArithmeticError):
    """A denominator vanished modulo the prime at the chosen point; another seed or
    prime avoids it."""


def residue(value: Fraction, q: int) -> int:
    """A rational number modulo the prime ``q``.

    Parameters
    ----------
    value : Fraction
        The number.
    q : int
        The prime.

    Returns
    -------
    int
        ``value`` modulo ``q``, in ``[0, q)``.

    Raises
    ------
    UnluckyPointError
        If the denominator is divisible by ``q``.
    """
    if value.denominator % q == 0:
        raise UnluckyPointError(f"the constant {value} has a denominator divisible by {q}.")
    return value.numerator * pow(value.denominator, -1, q) % q


def row_echelon(matrix: np.ndarray, q: int) -> tuple[np.ndarray, list[int]]:
    """The reduced row echelon form of an integer matrix modulo the prime ``q``.

    Parameters
    ----------
    matrix : np.ndarray
        Integer entries, shape ``(rows, cols)``; reduced modulo ``q`` first.
    q : int
        The prime, at most ``2**27`` so a product of two residues fits in int64.

    Returns
    -------
    reduced : np.ndarray
        The reduced form, shape ``(rows, cols)``; its first ``len(pivots)`` rows
        are the nonzero ones.
    pivots : list[int]
        The pivot column of each nonzero row, in order.
    """
    m = np.array(matrix, dtype=np.int64) % q
    rows, cols = m.shape
    pivots: list[int] = []
    for c in range(cols):
        r = len(pivots)
        if r == rows:
            break
        nonzero = np.nonzero(m[r:, c])[0]
        if nonzero.size == 0:
            continue
        p = r + int(nonzero[0])
        m[[r, p]] = m[[p, r]]
        m[r] = m[r] * pow(int(m[r, c]), -1, q) % q
        others = np.nonzero(m[:, c])[0]
        others = others[others != r]
        m[others] = (m[others] - m[others, c][:, None] * m[r] % q) % q
        pivots.append(c)
    return m, pivots


def rank(matrix: np.ndarray, q: int) -> int:
    """The rank of an integer matrix modulo the prime ``q``.

    Parameters
    ----------
    matrix : np.ndarray
        Integer entries, shape ``(rows, cols)``.
    q : int
        The prime.

    Returns
    -------
    int
        The rank over the integers modulo ``q``, which is at most the rank over
        the rationals.
    """
    return len(row_echelon(matrix, q)[1])


def null_space(matrix: np.ndarray, q: int) -> tuple[np.ndarray, list[int]]:
    """A basis of the null space of an integer matrix modulo the prime ``q``.

    Each basis vector has a 1 in one free (non-pivot) column, 0 in the other
    free columns, and whatever the pivot columns need; this basis is determined
    by the matrix and the free columns alone, so it is the same modulo any prime
    at which the pivots are the same, which is what lets bases modulo several
    primes be combined.

    Parameters
    ----------
    matrix : np.ndarray
        Integer entries, shape ``(rows, cols)``.
    q : int
        The prime.

    Returns
    -------
    basis : np.ndarray
        Shape ``(cols - rank, cols)``.
    free : list[int]
        The free column of each basis vector.
    """
    reduced, pivots = row_echelon(matrix, q)
    cols = reduced.shape[1]
    pivot_set = set(pivots)
    free = [c for c in range(cols) if c not in pivot_set]
    basis = np.zeros((len(free), cols), dtype=np.int64)
    for k, f in enumerate(free):
        basis[k, f] = 1
        for i, c in enumerate(pivots):
            basis[k, c] = -reduced[i, f] % q
    return basis, free


def combine(residues: Sequence[int], primes: Sequence[int]) -> tuple[int, int]:
    """One residue modulo the product of the primes, by the Chinese remainder theorem.

    Parameters
    ----------
    residues : Sequence[int]
        The value modulo each prime.
    primes : Sequence[int]
        Distinct primes.

    Returns
    -------
    value : int
        The value modulo ``modulus``, in ``[0, modulus)``.
    modulus : int
        The product of the primes.
    """
    value, modulus = 0, 1
    for r, p in zip(residues, primes, strict=True):
        step = (r - value) * pow(modulus, -1, p) % p
        value += modulus * step
        modulus *= p
    return value, modulus


def reconstruct(value: int, modulus: int) -> Fraction | None:
    """The rational ``a / b`` with ``a = value * b`` modulo ``modulus`` and both small.

    Wang's rational reconstruction: the extended Euclidean algorithm on
    ``(modulus, value)``, stopped at the first remainder below
    ``sqrt(modulus / 2)``. A fraction whose numerator and denominator are both
    below that bound is the unique such one, so it is found; a larger one is not,
    and then ``None`` (or a wrong small fraction, which an exact check rejects).

    Parameters
    ----------
    value : int
        The residue.
    modulus : int
        The modulus, a prime or a product of primes.

    Returns
    -------
    Fraction or None
        The fraction, or ``None`` when no fraction with both parts below the
        bound exists.
    """
    bound = isqrt(modulus // 2)
    r0, r1 = modulus, value % modulus
    s0, s1 = 0, 1
    while r1 > bound:
        quotient = r0 // r1
        r0, r1 = r1, r0 - quotient * r1
        s0, s1 = s1, s0 - quotient * s1
    if s1 == 0 or abs(s1) > bound:
        return None
    return Fraction(r1, s1)
