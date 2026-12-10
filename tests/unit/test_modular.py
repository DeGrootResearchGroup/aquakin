"""Linear algebra modulo a prime and the lift back to the rationals (``aquakin.core.modular``).

Each result is checked against arithmetic done by hand or against its defining
property (a null vector is annihilated; a reconstructed fraction has the
residue it came from).
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from aquakin.core.modular import (
    UnluckyPointError,
    combine,
    null_space,
    rank,
    reconstruct,
    residue,
    row_echelon,
)

P1, P2 = 134217689, 67108859


def test_rank_modulo_a_prime():
    """Rank of [[1, 2], [2, 4]] is 1 over the rationals; [[1, 2], [3, 4]] has
    determinant -2, so rank 2 mod 7 and rank 1 mod 2."""
    assert rank([[1, 2], [2, 4]], 7) == 1
    assert rank([[1, 2], [3, 4]], 7) == 2
    assert rank([[1, 2], [3, 4]], 2) == 1
    assert rank([[0, 0], [0, 0]], 7) == 0


def test_row_echelon_reduces_to_identity_on_the_pivots():
    """[[2, 4, 1], [1, 2, 3]] mod 7: pivots in columns 0 and 2, and the reduced
    rows are [1, 2, 0] and [0, 0, 1] (column 1 is twice column 0)."""
    reduced, pivots = row_echelon(np.array([[2, 4, 1], [1, 2, 3]]), 7)
    assert pivots == [0, 2]
    np.testing.assert_array_equal(reduced, [[1, 2, 0], [0, 0, 1]])


def test_null_space_is_annihilated_and_has_the_right_dimension():
    """x + 2y + 3z = 0 (twice) has a two-dimensional null space with free
    columns y and z: (-2, 1, 0) and (-3, 0, 1), here modulo 7."""
    m = np.array([[1, 2, 3], [2, 4, 6]])
    basis, free = null_space(m, 7)
    assert free == [1, 2]
    np.testing.assert_array_equal(basis, [[5, 1, 0], [4, 0, 1]])
    np.testing.assert_array_equal(m @ basis.T % 7, 0)


def test_residue_of_a_fraction_and_an_unlucky_denominator():
    """1/3 mod 7 is 5 (3 * 5 = 15 = 1 mod 7); a denominator the prime divides is refused."""
    assert residue(Fraction(1, 3), 7) == 5
    assert residue(Fraction(-2), 7) == 5
    with pytest.raises(UnluckyPointError, match="denominator divisible by 7"):
        residue(Fraction(1, 14), 7)


def test_chinese_remainder():
    """2 mod 3 and 3 mod 5 is 8 mod 15."""
    assert combine([2, 3], [3, 5]) == (8, 15)


def test_reconstruct_small_fractions_and_refuse_where_none_is_small():
    """-7/16 comes back from one prime. 123457/9876 is past one prime's bound,
    and the fraction returned there has the same residue but is not it; two
    primes combined recover it. Where no fraction has both parts under the
    bound, none is returned (8 mod 101: bound 7)."""
    assert reconstruct(residue(Fraction(-7, 16), P1), P1) == Fraction(-7, 16)
    big = Fraction(123457, 9876)
    one = reconstruct(residue(big, P1), P1)
    assert one is not None and one != big and residue(one, P1) == residue(big, P1)
    both = combine([residue(big, P1), residue(big, P2)], [P1, P2])
    assert reconstruct(*both) == big
    assert reconstruct(8, 101) is None
