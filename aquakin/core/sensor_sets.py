"""Minimal sensor sets for structural identifiability, with a proof of the whole family.

Which species must be measured, at the least, for a chosen set of parameters
and initial states (the *targets*) to be locally structurally identifiable?

Measuring more never hurts: adding an output adds rows to the observability
Jacobian, so its null space can only shrink, and a column that was
identifiable stays so. The sensor sets that identify the targets are therefore
an *up-set* of the candidates, determined by its minimal members; the sets that
do not are the down-set below, determined by its maximal members.

- :func:`sensor_lattice` screens every nonempty subset of the candidates with
  the rank test (each candidate's rows are computed once, by
  :func:`~aquakin.core.structural_identifiability.observability_rows`), and
  :meth:`SensorLattice.sufficient` and :meth:`SensorLattice.insufficient` read
  the two families' extreme members off it. The screen is probabilistic, like
  the rank test.
- :func:`certify_sensor_sets` proves it. The maximal insufficient sets are
  computed from the minimal sufficient ones combinatorially (the largest sets
  containing none of them), so together they classify every subset: a subset
  either contains a minimal sufficient set or lies inside a maximal
  insufficient one. Proving each minimal set sufficient (a
  :func:`~aquakin.core.symmetries.certify` certificate whose symmetries span
  the deficiency) and each maximal one insufficient (a proved symmetry that
  moves a target) then proves the verdict for every subset, by monotonicity.
"""

from __future__ import annotations

from collections.abc import Iterable, MutableMapping
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from aquakin.core.modular import null_space
from aquakin.core.rational import RationalSystem
from aquakin.core.structural_identifiability import (
    DEFAULT_PRIME,
    local_identifiability,
    observability_rows,
)
from aquakin.core.symmetries import IdentifiabilityCertificate, certify, find_symmetries

SensorSet = tuple[str, ...]


@dataclass(frozen=True)
class SensorLattice:
    """What each set of candidate sensors identifies, from :func:`sensor_lattice`.

    Attributes
    ----------
    candidates : tuple[str, ...]
        The species and observables that might be measured.
    columns : tuple[str, ...]
        The tested columns, as in
        :class:`~aquakin.core.structural_identifiability.LocalIdentifiability`.
    identifiable : dict[tuple[str, ...], frozenset[str]]
        For every nonempty subset of the candidates (a tuple in candidate
        order), the columns the rank test finds identifiable when it is
        measured.
    known_initial : tuple[str, ...]
        The species whose initial value is known.
    seed : int
        The seed of the rank test's point.
    prime : int
        The prime the screen was done modulo.
    """

    candidates: tuple[str, ...]
    columns: tuple[str, ...]
    identifiable: dict[SensorSet, frozenset[str]] = field(repr=False)
    known_initial: tuple[str, ...]
    seed: int
    prime: int

    @property
    def attainable(self) -> frozenset[str]:
        """The columns identifiable when every candidate is measured."""
        return self.identifiable[self.candidates]

    def sufficient(self, targets: Iterable[str]) -> tuple[SensorSet, ...]:
        """The minimal sensor sets that identify every target.

        Parameters
        ----------
        targets : Iterable[str]
            Columns that must be identifiable.

        Returns
        -------
        tuple[tuple[str, ...], ...]
            Each minimal set, smallest first; empty when even every candidate
            together does not identify the targets.

        Raises
        ------
        KeyError
            If a target is not a column.
        ValueError
            If no target is given.
        """
        wanted = self._targets(targets)
        found: list[SensorSet] = []
        for sensors in self._subsets():
            if wanted <= self.identifiable[sensors] and not any(
                set(m) <= set(sensors) for m in found
            ):
                found.append(sensors)
        return tuple(found)

    def insufficient(self, targets: Iterable[str]) -> tuple[SensorSet, ...]:
        """The maximal sensor sets that contain no set of :meth:`sufficient`.

        They are computed from the minimal sufficient sets, not from the
        screen, so every subset either contains a sufficient set or lies inside
        one of these.

        Parameters
        ----------
        targets : Iterable[str]
            Columns that must be identifiable.

        Returns
        -------
        tuple[tuple[str, ...], ...]
            Each maximal set, largest first; empty when every single candidate
            is sufficient.

        Raises
        ------
        KeyError
            If a target is not a column.
        ValueError
            If no target is given.
        """
        minimal = [set(m) for m in self.sufficient(targets)]

        def covers(sensors: Iterable[str]) -> bool:
            return any(m <= set(sensors) for m in minimal)

        found = [
            sensors
            for sensors in self._subsets()
            if not covers(sensors)
            and all(covers((*sensors, c)) for c in self.candidates if c not in sensors)
        ]
        return tuple(sorted(found, key=lambda s: -len(s)))

    def _subsets(self) -> Iterable[SensorSet]:
        """Every nonempty subset, smallest first, each in candidate order."""
        for size in range(1, len(self.candidates) + 1):
            yield from combinations(self.candidates, size)

    def _targets(self, targets: Iterable[str]) -> frozenset[str]:
        wanted = frozenset(targets)
        if not wanted:
            raise ValueError("At least one target column is needed.")
        for t in sorted(wanted):
            if t not in self.columns:
                raise KeyError(f"Target '{t}' is not a column; the columns are {self.columns}.")
        return wanted


def sensor_lattice(
    system: RationalSystem,
    candidates: Iterable[str],
    *,
    known_initial: Iterable[str] = (),
    seed: int = 0,
    prime: int = DEFAULT_PRIME,
) -> SensorLattice:
    """Screen every set of candidate sensors with the rank test.

    A column is identifiable from a set of outputs when every vector of the
    Jacobian's null space is zero on it. A set that contains one already
    identifying everything the full candidate set does is not computed, by
    monotonicity.

    Parameters
    ----------
    system : RationalSystem
        The exported reaction term.
    candidates : Iterable[str]
        The species and observables that might be measured, without repeats.
    known_initial : Iterable[str], optional
        The species whose initial concentration is known.
    seed : int, default 0
        Seeds the random point; :func:`certify_sensor_sets` uses the same one.
    prime : int, optional
        The prime modulus, at most :data:`DEFAULT_PRIME`.

    Returns
    -------
    SensorLattice
        What each nonempty subset identifies.

    Raises
    ------
    ValueError
        If a candidate is repeated, or as
        :func:`~aquakin.core.structural_identifiability.local_identifiability`.
    KeyError
        If a candidate or a known initial state is not a species of the system.

    Examples
    --------
    >>> import aquakin
    >>> from aquakin.core.rational import rational_system
    >>> system = rational_system(aquakin.load_model_from_file("tests/fixtures/simple_model.yaml"))
    >>> lattice = sensor_lattice(system, ["A", "B"])
    >>> lattice.sufficient(["A_to_B.k"]), lattice.insufficient(["x0[B]"])
    ((('A',), ('B',)), (('A',),))
    """
    candidates = tuple(candidates)
    if len(set(candidates)) != len(candidates):
        raise ValueError(f"A candidate sensor is repeated in {candidates}.")
    rows = observability_rows(
        system, candidates, known_initial=known_initial, seed=seed, prime=prime
    )

    def identified(sensors: SensorSet) -> frozenset[str]:
        basis, _ = null_space(np.vstack([rows.rows[c] for c in sensors]), prime)
        moved = np.any(basis != 0, axis=0)
        return frozenset(c for c, m in zip(rows.columns, moved, strict=True) if not m)

    best = identified(candidates)
    identifiable: dict[SensorSet, frozenset[str]] = {}
    for size in range(1, len(candidates) + 1):
        for sensors in combinations(candidates, size):
            below = (s for s in combinations(sensors, size - 1) if s)
            if any(identifiable[s] == best for s in below):
                identifiable[sensors] = best
            else:
                identifiable[sensors] = identified(sensors)
    return SensorLattice(
        candidates=candidates,
        columns=rows.columns,
        identifiable=identifiable,
        known_initial=rows.known_initial,
        seed=seed,
        prime=prime,
    )


@dataclass(frozen=True)
class SensorSetCertificate:
    """The outcome of :func:`certify_sensor_sets`.

    Attributes
    ----------
    targets : frozenset[str]
        The columns that must be identifiable.
    sufficient : tuple[tuple[str, ...], ...]
        The minimal sensor sets that identify the targets.
    insufficient : tuple[tuple[str, ...], ...]
        The maximal sensor sets that contain none of them.
    proved : bool
        Whether every set in ``sufficient`` is proved to identify every target
        and every set in ``insufficient`` is proved not to. Every subset of the
        candidates is then classified with proof: it identifies the targets
        exactly when it contains a set of ``sufficient``.
    witness : dict[tuple[str, ...], str]
        For each insufficient set proved so, a target that a proved symmetry
        moves (named by its certificate's ``witness``).
    certificates : dict[tuple[str, ...], IdentifiabilityCertificate]
        The certificate of each set in ``sufficient`` and ``insufficient``.
    """

    targets: frozenset[str]
    sufficient: tuple[SensorSet, ...]
    insufficient: tuple[SensorSet, ...]
    proved: bool
    witness: dict[SensorSet, str]
    certificates: dict[SensorSet, IdentifiabilityCertificate] = field(repr=False)


def certify_sensor_sets(
    system: RationalSystem,
    lattice: SensorLattice,
    targets: Iterable[str],
    *,
    certificates: MutableMapping[SensorSet, IdentifiabilityCertificate] | None = None,
) -> SensorSetCertificate:
    """Prove which sensor sets identify the targets.

    Each minimal sufficient and maximal insufficient set of ``lattice`` is
    certified with :func:`~aquakin.core.structural_identifiability.local_identifiability`,
    :func:`~aquakin.core.symmetries.find_symmetries` and
    :func:`~aquakin.core.symmetries.certify`, at the lattice's seed.

    Parameters
    ----------
    system : RationalSystem
        The exported reaction term the lattice was screened on.
    lattice : SensorLattice
        The screen, from :func:`sensor_lattice`.
    targets : Iterable[str]
        Columns that must be identifiable.
    certificates : MutableMapping, optional
        Certificates already computed, by sensor set; the ones this call
        computes are added, so a set shared by several calls (for different
        targets on one lattice) is certified once.

    Returns
    -------
    SensorSetCertificate
        The two families and whether every member is proved.

    Raises
    ------
    KeyError
        If a target is not a column.
    ValueError
        If no target is given.

    Examples
    --------
    >>> import aquakin
    >>> from aquakin.core.rational import rational_system
    >>> system = rational_system(aquakin.load_model_from_file("tests/fixtures/simple_model.yaml"))
    >>> lattice = sensor_lattice(system, ["A", "B"])
    >>> cert = certify_sensor_sets(system, lattice, ["x0[B]"])
    >>> cert.sufficient, cert.insufficient, cert.witness, cert.proved
    ((('B',),), (('A',),), {('A',): 'x0[B]'}, True)
    """
    wanted = lattice._targets(targets)
    sufficient = lattice.sufficient(wanted)
    insufficient = lattice.insufficient(wanted)
    known = certificates if certificates is not None else {}
    for sensors in sufficient + insufficient:
        if sensors not in known:
            known[sensors] = _certificate(system, lattice, sensors)
    witness = {}
    for sensors in insufficient:
        moved = [t for t in sorted(wanted) if not known[sensors].identifiable[t]]
        if moved:
            witness[sensors] = moved[0]
    proved = len(witness) == len(insufficient) and all(
        known[s].proved and all(known[s].identifiable[t] for t in wanted) for s in sufficient
    )
    return SensorSetCertificate(
        targets=wanted,
        sufficient=sufficient,
        insufficient=insufficient,
        proved=proved,
        witness=witness,
        certificates={s: known[s] for s in sufficient + insufficient},
    )


def _certificate(
    system: RationalSystem, lattice: SensorLattice, sensors: SensorSet
) -> IdentifiabilityCertificate:
    result = local_identifiability(
        system,
        sensors,
        known_initial=lattice.known_initial,
        seed=lattice.seed,
        prime=lattice.prime,
    )
    return certify(system, result, find_symmetries(system, sensors, seed=lattice.seed))
