"""Minimal sensor sets (``aquakin.core.sensor_sets``).

Batch Monod growth, ``S' = -g / Y``, ``X' = g``, ``g = mu S X / (K + S)``,
has a sensor lattice that can be worked out by hand:

- Measuring ``S``: only ``g / Y`` is seen, which ``X -> l X, Y -> l Y`` keeps,
  so ``x0[S]``, ``mu`` and ``K`` are identifiable and ``x0[X]``, ``Y`` are not.
- Measuring ``X``: ``X' / X = mu S / (K + S)`` with ``S = S0 - (X - X0) / Y``
  is kept by ``S -> l S, K -> l K, Y -> Y / l``, so only ``x0[X]`` and ``mu``
  are identifiable.
- Measuring both: ``S`` gives ``S0``, ``mu``, ``K``; ``X`` gives ``X0``; and
  ``S' = -g / Y`` then gives ``Y``. Everything is identifiable.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest

from aquakin.core import sensor_sets
from aquakin.core.modular import rank
from aquakin.core.rational import rational_system
from aquakin.core.sensor_sets import (
    SensorLattice,
    certify_sensor_sets,
    sensor_lattice,
)
from aquakin.core.structural_identifiability import (
    DEFAULT_PRIME,
    local_identifiability,
    observability_rows,
)
from tests.helpers import monod_system

COLUMNS = ("x0[S]", "x0[X]", "mu", "K", "Y")
MONOD = {
    ("S",): frozenset({"x0[S]", "mu", "K"}),
    ("X",): frozenset({"x0[X]", "mu"}),
    ("S", "X"): frozenset(COLUMNS),
}


@pytest.fixture(scope="module")
def monod():
    return monod_system()


@pytest.fixture(scope="module")
def monod_lattice(monod):
    return sensor_lattice(monod, ["S", "X"])


def made_lattice(identifiable, candidates=("a", "b", "c")):
    """A lattice with a given screen, for the families' combinatorics alone."""
    return SensorLattice(
        candidates=candidates,
        columns=("p", "q"),
        identifiable={k: frozenset(v) for k, v in identifiable.items()},
        known_initial=(),
        seed=0,
        prime=DEFAULT_PRIME,
    )


def test_monod_lattice_matches_the_hand_derivation(monod_lattice):
    assert monod_lattice.columns == COLUMNS
    assert monod_lattice.identifiable == MONOD
    assert monod_lattice.attainable == frozenset(COLUMNS)


@pytest.mark.parametrize(
    "targets, sufficient, insufficient",
    [
        (["mu"], (("S",), ("X",)), ()),
        (["K"], (("S",),), (("X",),)),
        (["x0[X]"], (("X",),), (("S",),)),
        (["x0[S]", "x0[X]"], (("S", "X"),), (("S",), ("X",))),
        (["Y"], (("S", "X"),), (("S",), ("X",))),
    ],
)
def test_monod_families_are_proved(monod, monod_lattice, targets, sufficient, insufficient):
    """The proof certifies the hand-derived families, each insufficient set
    with a target its symmetry moves."""
    assert monod_lattice.sufficient(targets) == sufficient
    assert monod_lattice.insufficient(targets) == insufficient
    cert = certify_sensor_sets(monod, monod_lattice, targets)
    assert cert.proved
    assert cert.targets == frozenset(targets)
    assert (cert.sufficient, cert.insufficient) == (sufficient, insufficient)
    for sensors in insufficient:
        assert cert.witness[sensors] in targets
        assert cert.witness[sensors] not in MONOD[sensors]
    assert set(cert.certificates) == set(sufficient + insufficient)


def test_x_alone_has_the_substrate_scaling(monod, monod_lattice):
    """The witness for measuring X alone is the scaling of S, K and Y."""
    cert = certify_sensor_sets(monod, monod_lattice, ["K"])
    proof = cert.certificates[("X",)]
    symmetry = proof.symmetries[proof.witness["K"]]
    assert symmetry.moves("x0[S]") and symmetry.moves("Y")
    assert not symmetry.moves("x0[X]") and not symmetry.moves("mu")


@pytest.mark.parametrize(
    "screen, targets, sufficient, insufficient",
    [
        # Two incomparable minimal sets; the maximal insufficient sets avoid both.
        (
            {("a",): "", ("b",): "", ("c",): "", ("a", "b"): "p", ("a", "c"): "",
             ("b", "c"): "p", ("a", "b", "c"): "p"},
            ["p"],
            (("a", "b"), ("b", "c")),
            (("a", "c"), ("b",)),
        ),
        # Nothing identifies q: the full set is the one insufficient set.
        (
            {("a",): "p", ("b",): "", ("c",): "", ("a", "b"): "p", ("a", "c"): "p",
             ("b", "c"): "", ("a", "b", "c"): "p"},
            ["q"],
            (),
            (("a", "b", "c"),),
        ),
        # A superset of a minimal set is not listed again.
        (
            {("a",): "p", ("b",): "", ("c",): "", ("a", "b"): "p", ("a", "c"): "p",
             ("b", "c"): "", ("a", "b", "c"): "p"},
            ["p"],
            (("a",),),
            (("b", "c"),),
        ),
    ],
)
def test_families_of_a_made_screen(screen, targets, sufficient, insufficient):
    lattice = made_lattice(screen)
    assert lattice.sufficient(targets) == sufficient
    assert lattice.insufficient(targets) == insufficient


def test_every_single_sensor_sufficient_leaves_nothing_insufficient(monod_lattice):
    assert monod_lattice.insufficient(["mu"]) == ()


@pytest.mark.parametrize(
    "targets, error, match",
    [([], ValueError, "At least one target"), (["Z"], KeyError, "Target 'Z' is not a column")],
)
def test_bad_targets(monod, monod_lattice, targets, error, match):
    with pytest.raises(error, match=match):
        monod_lattice.sufficient(targets)
    with pytest.raises(error, match=match):
        certify_sensor_sets(monod, monod_lattice, targets)


@pytest.mark.parametrize(
    "candidates, error, match",
    [
        (["S", "S"], ValueError, "A candidate sensor is repeated"),
        (["Z"], KeyError, "Output 'Z' is not a species"),
        ([], ValueError, "needs at least one measured species"),
    ],
)
def test_bad_candidates(monod, candidates, error, match):
    with pytest.raises(error, match=match):
        sensor_lattice(monod, candidates)


def test_a_wrong_screen_is_not_proved(monod):
    """A screen that calls X sufficient for K, or S insufficient for mu, fails
    its proof: the certificate of the set contradicts it."""
    wrong_sufficient = SensorLattice(
        candidates=("S", "X"),
        columns=COLUMNS,
        identifiable={**MONOD, ("X",): frozenset({"x0[X]", "mu", "K"})},
        known_initial=(),
        seed=0,
        prime=DEFAULT_PRIME,
    )
    assert not certify_sensor_sets(monod, wrong_sufficient, ["K"]).proved
    wrong_insufficient = SensorLattice(
        candidates=("S", "X"),
        columns=COLUMNS,
        identifiable={**MONOD, ("S",): frozenset({"x0[S]", "K"})},
        known_initial=(),
        seed=0,
        prime=DEFAULT_PRIME,
    )
    cert = certify_sensor_sets(monod, wrong_insufficient, ["mu"])
    assert cert.insufficient == (("S",),)
    assert cert.witness == {}
    assert not cert.proved


def test_certificates_are_shared_between_targets(monod, monod_lattice, monkeypatch):
    shared = {}
    certify_sensor_sets(monod, monod_lattice, ["K"], certificates=shared)
    assert set(shared) == {("S",), ("X",)}
    calls = []
    real = sensor_sets._certificate
    monkeypatch.setattr(
        sensor_sets, "_certificate", lambda *a: calls.append(a[2]) or real(*a)
    )
    cert = certify_sensor_sets(monod, monod_lattice, ["Y"], certificates=shared)
    assert calls == [("S", "X")]
    assert cert.proved


def test_known_initial_state_reaches_the_lattice(monod):
    """Knowing S0 removes the scaling of S, K and Y seen through X, so X alone
    then identifies K and Y; S alone still leaves the yield's scaling."""
    lattice = sensor_lattice(monod, ["S", "X"], known_initial=["S"])
    assert lattice.known_initial == ("S",)
    assert lattice.identifiable[("X",)] == frozenset({"x0[X]", "mu", "K", "Y"})
    cert = certify_sensor_sets(monod, lattice, ["Y"])
    assert cert.sufficient == (("X",),) and cert.insufficient == (("S",),)
    assert cert.proved


def test_asm1_lattice_matches_the_rank_test_on_every_subset(asm1):
    """Every subset, the pruned ones included, gives what the rank test gives
    on that set; and identifiability only grows with the set."""
    system = rational_system(asm1)
    candidates = ("SO", "SNH", "SNO")
    lattice = sensor_lattice(system, candidates)
    for size in (1, 2, 3):
        for sensors in combinations(candidates, size):
            result = local_identifiability(system, sensors)
            found = frozenset(c for c in result.columns if result.identifiable[c])
            assert lattice.identifiable[sensors] == found
            for more in lattice.identifiable:
                if set(sensors) <= set(more):
                    assert found <= lattice.identifiable[more]
    assert len(lattice.attainable) == len(lattice.columns) - 4


@pytest.mark.parametrize("known", [(), ("S",)])
def test_observability_rows_reproduce_the_rank_test(monod, known):
    """Stacked rows have the rank test's rank, at the rank test's point."""
    rows = observability_rows(monod, ["S", "X"], known_initial=known, seed=3)
    for outputs in (["S"], ["X"], ["S", "X"]):
        result = local_identifiability(monod, outputs, known_initial=known, seed=3)
        stacked = [rows.rows[o] for o in outputs]
        assert rank(np.vstack(stacked), rows.prime) == result.rank
        assert rows.point == result.point
    assert rows.columns == result.columns
    assert rows.known_initial == known
    if known:
        assert rows.order == len(monod.states) + len(monod.parameters)
    else:
        # Each candidate's chain stops where the rank test's would for it alone.
        alone = [local_identifiability(monod, [o], seed=3).order for o in ("S", "X")]
        assert rows.order == max(alone) < len(monod.states) + len(monod.parameters)


def test_an_observable_is_a_candidate_sensor(simple_model):
    """For ``A -> B``: ``A + B`` alone identifies no single column (it is the
    constant ``A0 + B0``); with ``A`` it adds ``B0``, so the pair identifies all."""
    system = rational_system(simple_model, observables={"total": "[A] + [B]"})
    lattice = sensor_lattice(system, ["A", "total"])
    assert lattice.identifiable == {
        ("A",): frozenset({"x0[A]", "A_to_B.k"}),
        ("total",): frozenset(),
        ("A", "total"): frozenset({"x0[A]", "x0[B]", "A_to_B.k"}),
    }
    cert = certify_sensor_sets(system, lattice, ["x0[B]"])
    assert cert.sufficient == (("A", "total"),)
    assert cert.insufficient == (("A",), ("total",))
    assert cert.proved
