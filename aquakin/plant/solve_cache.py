"""Compiled-solve and kernel memoization for :class:`Plant`.

A ``Plant`` compiles its stiff monolithic solve once and reuses it across
repeated solves -- a parameter sweep / Monte Carlo that builds the plant once and
solves it many times, or a warm-started steady-state-then-dynamic run. That
memoization -- the jitted forward solves, the PTC steady-state solves, and the
natural-parameter / pseudo-arclength continuation kernels -- is solver-run state,
not part of the flowsheet definition.

:class:`SolveCache` owns it in one place so a single :meth:`invalidate` drops
*every* compiled artefact, and a condition / topology mutator never has to
remember which named dict to clear. That is the bug this collaborator closes: a
compiled solve bakes in the reactor conditions, so a mutator that clears some
caches but not others (e.g. the forward + steady solves but not the continuation
kernels) leaves a solve that silently reuses the old conditions -- a stale-result
bug with no error.

The colored-Jacobian builders are *structural* sparsity caches (keyed to the
state layout, not the compiled solve), so they live in
:class:`~aquakin.plant.colored.ColoredJacobianManager` and are reset only on a
state-layout change. :meth:`invalidate` here covers the compiled solves, which go
stale on **any** condition-value *or* layout change -- so a value-only change
(``set_temperature``) invalidates the solves while leaving the still-valid
colored pattern in place, and a layout change (``set_temperature_model``)
invalidates both.

It is a plain value object: a ``Plant`` holds exactly one (``plant._solve_cache``)
and reads/populates its dicts from the solve paths. Unlike ``RecycleResolver`` /
``ColoredJacobianManager`` it needs no back-reference to the plant -- it owns
storage, not plant-dependent logic. :func:`structure_changed` is the one place
a structure change (a unit, connection or influent added) clears this cache
together with the plant's other structure-derived state.

**Sharing between plants built from one spec.** A plant rebuilt from the same
flowsheet spec compiles the same programs, and a study run or the editor's
worker rebuilds the plant on every run. So a plant built by
:meth:`Plant.from_spec` is given an identity (:meth:`SolveCache.share_as`: its
class and the fingerprint of the spec *as built*, the loaded models' and
influent tables' own digests included), and its forward and steady-state
solves are also kept in a process-wide store under that identity, where every
other plant of the same identity finds them. Equal identities mean the same
units, settings, wiring, options, model content and influent data, hence the
same compiled program. The identity lasts only while the plant is exactly as
built: any :meth:`SolveCache.invalidate` (a condition or structure mutator)
drops it and withdraws what the plant published, because a published program
closes over the plant that built it and a retrace would read its new state. A
plant reads a shared program without copying it, so a withdrawn one is never
reused. The store keeps the :data:`SHARED_LIMIT` most recently used programs:
each holds its plant and its executables alive.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import NamedTuple

import jax

from aquakin.integrate.trace_release import program_added
from aquakin.plant.colored import ColoredJacobianManager
from aquakin.plant.derived import (
    Same,
    check_constructible,
    fields_snapshot,
    snapshot,
    unit_snapshot,
)
from aquakin.plant.errors import WiringError
from aquakin.plant.recycle import RecycleResolver
from aquakin.plant.temperature_check import refuse_ignored_influent_temperature
from aquakin.plant.unit_group import refuse_lost_group_edits

#: The most compiled programs the process-wide store keeps; the least recently
#: used is dropped first. A study run uses up to about three (an initial steady
#: state, the solve, a sensitivity), and each holds its plant and executables
#: (some 80 MB for a BSM1 steady-state solve), so the bound is kept small.
SHARED_LIMIT = 4

#: The most compiled programs a plant keeps in each of its own stores (``jit``
#: and ``steady_jit``); the least recently used is dropped first. A study's
#: solves need a few (an initial steady state, the solve with and without a
#: ``t_eval``, a sensitivity), but a loop over a setting the key holds (a
#: tolerance sweep, a growing ``t_eval``) adds one per value, at 0.1 to 1 GB each
#: on BSM2. A dropped program is compiled again if it is needed.
PLANT_LIMIT = 8

# ``(identity, store, key) -> (value, *keep_alive)``, most recently used last.
_SHARED: OrderedDict = OrderedDict()
# Plants of one process may solve on several threads (the editor's tests run
# studies on threads).
_SHARED_LOCK = threading.Lock()

# The stores a plant shares; the continuation and arclength kernels close over
# values taken from one call (a known solution's scale) that their keys omit, so
# they stay with the plant that built them.
_SHAREABLE = ("jit", "steady_jit")


def clear_shared() -> None:
    """Drop every compiled program in the process-wide store.

    The plants keep their own; a plant built afterwards compiles afresh.
    """
    with _SHARED_LOCK:
        _SHARED.clear()


def shared_size() -> int:
    """The number of compiled programs in the process-wide store."""
    with _SHARED_LOCK:
        return len(_SHARED)


class SolveCache:
    """Owns a :class:`Plant`'s compiled-solve and kernel memoization, with one
    :meth:`invalidate`. See the module docstring."""

    def __init__(self):
        # Jitted forward solves (and the ``solve_sensitivity`` [y; S] solves,
        # under a "solve_sensitivity" key), keyed by call signature + solver
        # settings. The plant RHS closes over the (static) unit graph, so once
        # compiled the same solve is reused across repeated solves -- without it
        # every solve rebuilds the RHS closure and Diffrax recompiles the whole
        # stiff plant (~tens of seconds) each call.
        self.jit: OrderedDict = OrderedDict()
        # Compiled PTC steady-state forward solves, keyed by settings. The eager
        # ``jax.lax.while_loop`` in ``ptc_forward`` re-traces and recompiles on
        # every call (~12-17 s for BSM2), so a persisted jitted solver lets a
        # repeated concrete ``steady_state`` (a sweep / multistart / figure regen)
        # pay that compile once and reuse it (~40 ms run thereafter).
        self.steady_jit: OrderedDict = OrderedDict()
        # Jitted natural-parameter continuation kernels (the PTC-corrector
        # predictor-corrector), keyed by PTC settings, so a screen over many
        # targets from one known point compiles once.
        self.continuation_kernels: dict = {}
        # Jitted pseudo-arclength continuation kernels, keyed by settings.
        self.arclength_kernels: dict = {}
        # The identity under which this plant's solves are shared, or ``None``.
        self.shared_as = None
        # The process-wide keys this plant published, withdrawn on invalidation.
        self._published: set = set()
        # The settings the compiled programs were built from (``check_settings``):
        # ``{unit name: snapshot}`` taken at the last structure change, and the
        # influents' snapshot taken at the last solve.
        self.unit_settings: dict = {}
        self.influent_settings = None
        # ``{unit name: (class, settings snapshot)}`` of each unit as its
        # constructor last accepted it (``refuse_impossible_settings``).
        self.accepted: dict = {}
        # The operating parameters last accepted (``flow_setpoint.checked_settings``),
        # until a unit changes: its limits can depend on its other settings.
        self.accepted_parameters: bytes | None = None
        # The connections, temperature model and options, as of the last
        # structure change (``check_structure``).
        self.structure = None
        # ``{name: (snapshot as given, snapshot as put on the clock)}`` of each
        # influent (``adopt_replaced_influents``).
        self.influents_seen: dict = {}
        # Whether a compiled plant holds it (``plant_edited`` then gives the plant
        # a new one, so the two never keep programs under one key).
        self.taken = False

    def share_as(self, identity) -> None:
        """Share this plant's compiled solves with every plant of ``identity``.

        Parameters
        ----------
        identity : hashable
            Equal only for plants that compile identical programs (see the
            module docstring): :meth:`Plant.from_spec` passes the plant class
            and the fingerprint of the spec as built.
        """
        self.shared_as = identity

    def get(self, store: str, key):
        """The compiled program for ``key`` in ``store``, or ``None``.

        Looks in this plant's own ``store`` (``"jit"`` or ``"steady_jit"``),
        then, while the plant is shared, in the process-wide store. A hit in
        the plant's own store makes it the most recently used there.

        Parameters
        ----------
        store : str
            ``"jit"`` or ``"steady_jit"``.
        key : hashable or None
            The settings key; ``None`` (an uncacheable call) finds nothing.

        Returns
        -------
        object or None
            The cached value, or ``None`` on a miss: the caller then builds a
            program, which is counted (:func:`program_added`) here, since a
            solve inside a caller's trace (a gradient) keeps none.
        """
        found = self._find(store, key)
        if found is None:
            program_added()
        return found

    def _find(self, store: str, key):
        if key is None:
            return None
        own_store = getattr(self, store)
        own = own_store.get(key)
        if own is not None:
            own_store.move_to_end(key)
            return own
        if self.shared_as is None:
            return None
        full = (self.shared_as, store, key)
        with _SHARED_LOCK:
            entry = _SHARED.get(full)
            if entry is None:
                return None
            _SHARED.move_to_end(full)
        return entry[0]

    def put(self, store: str, key, value, *keep_alive) -> None:
        """Keep ``value`` for ``key`` in ``store``, and publish it while shared.

        The store keeps the :data:`PLANT_LIMIT` most recently used programs and
        drops the oldest beyond that.

        Parameters
        ----------
        store : str
            ``"jit"`` or ``"steady_jit"``.
        key : hashable
            The settings key.
        value : object
            The compiled program.
        *keep_alive : object
            Objects the key names by ``id`` (a custom adjoint), held with the
            published entry so their ``id`` cannot be reused while it lives.
        """
        if store not in _SHAREABLE:
            raise ValueError(f"no shared store {store!r}; expected one of {_SHAREABLE}")
        own_store = getattr(self, store)
        own_store[key] = value
        own_store.move_to_end(key)
        while len(own_store) > PLANT_LIMIT:
            own_store.popitem(last=False)
        if self.shared_as is None:
            return
        full = (self.shared_as, store, key)
        with _SHARED_LOCK:
            _SHARED[full] = (value, *keep_alive)
            _SHARED.move_to_end(full)
            while len(_SHARED) > SHARED_LIMIT:
                _SHARED.popitem(last=False)
        self._published.add(full)

    def built(self, store: str, key, build, *keep_alive):
        """The program for ``key``, built by ``build`` and kept where there is none yet.

        It is built outside any trace the caller runs in, as the reactors' is
        (:func:`~aquakin.integrate._cache.cached_jitted_solver`): it outlives that
        trace, so it must not close over one of its values.

        Parameters
        ----------
        store : str
            ``"jit"`` or ``"steady_jit"``.
        key : hashable or None
            The settings key; ``None`` (an uncacheable call) builds, and keeps nothing.
        build : callable
            Takes nothing and returns the program.
        *keep_alive : object
            As for :meth:`put`.

        Returns
        -------
        object
            The program.
        """
        found = self.get(store, key)
        if found is not None:
            return found
        if key is None:
            return build()
        with jax.ensure_compile_time_eval():
            found = build()
        self.put(store, key, found, *keep_alive)
        return found

    def invalidate(self, *, keep_shared: bool = False) -> None:
        """Drop every compiled solve / kernel.

        Call whenever a change would make a previously-compiled solve stale -- a
        reactor condition value (the compiled RHS bakes it in) or the flat state
        length. Cheap: the artefacts recompile lazily on the next solve. This is
        the single invalidation point so a mutator cannot clear one cache and
        forget another.

        Parameters
        ----------
        keep_shared : bool, optional
            Keep sharing (see the module docstring). Only for work every plant
            of the identity does the same way before it compiles: the plant's
            clock, resolved from its models, units and influents at the first
            solve. A change to the plant never passes it: the plant is then no
            longer the one its identity describes, so it stops sharing and
            withdraws what it published.
        """
        self.jit.clear()
        self.steady_jit.clear()
        self.continuation_kernels.clear()
        self.arclength_kernels.clear()
        if keep_shared:
            return
        self.shared_as = None
        with _SHARED_LOCK:
            for full in self._published:
                _SHARED.pop(full, None)
        self._published.clear()

    def successor(self) -> SolveCache:
        """An empty cache for the plant once it is edited, with the record of its
        settings this one kept."""
        new = SolveCache()
        new.unit_settings = self.unit_settings
        new.influent_settings = self.influent_settings
        new.structure = self.structure
        new.influents_seen = self.influents_seen
        return new


def plant_edited(plant) -> None:
    """Drop everything compiled or built for ``plant`` as it was before an edit.

    The one invalidation path of an edit, so a cache keyed on the plant cannot
    be cleared in one place and kept in another: the compiled solves and
    kernels (:meth:`SolveCache.invalidate`, which also ends sharing) and the
    coloured-Jacobian builders, whose patterns and seed matrices were built
    for the plant's right-hand side and state length before the edit (a model
    swapped in place changes the sparsity, an IFAS ``n_layers`` the length),
    and the recycle maps' constancy verdicts, which an edit can change (a pump
    flow made a schedule of time stops a cached map being constant).
    :func:`structure_changed` calls it, and so does every edit that keeps the
    structure: a unit setting or an influent changed in place, a temperature.

    A plant that was compiled shares these with its compiled plant, whose
    solutions are still read with them. The plant then gets new ones, and the
    compiled plant keeps its patterns and verdicts, which hold for it still.

    Parameters
    ----------
    plant : Plant
        The plant that was edited.
    """
    cache = plant._solve_cache
    cache.invalidate()
    if cache.taken:
        plant._solve_cache = cache.successor()
        plant._colored = ColoredJacobianManager(plant)
        plant._recycle = RecycleResolver(plant)
        return
    plant._colored.reset()
    plant._recycle.reset()


class PlantInputs(NamedTuple):
    """The record of everything a plant's structure and programs are built from."""

    units: tuple
    influents: tuple
    structure: tuple
    clock: tuple


def plant_inputs(plant) -> PlantInputs:
    """Record everything ``plant`` is built from, to find whether any of it changed.

    Every input a compiled program or a layout depends on besides ``params`` and
    the solver's settings: the units (:func:`~aquakin.plant.derived.unit_snapshot`),
    the influents, the connections, the temperature model, the options, the
    builder's parameter defaults and the clock.

    Parameters
    ----------
    plant : Plant or CompiledPlant
        The plant, its layouts settled.

    Returns
    -------
    PlantInputs
        Equal for the same plant exactly when none of them was edited, as far as
        :func:`~aquakin.plant.derived.snapshot` sees.
    """
    return PlantInputs(
        units=tuple((name, unit_snapshot(unit)) for name, unit in plant.units.items()),
        influents=(
            tuple((n, snapshot(s)) for n, s in plant.influents.items()),
            tuple((n, snapshot(s)) for n, s in plant._influents_added.items()),
        ),
        structure=_structure_snapshot(plant),
        clock=(
            plant._declared_time_unit,
            tuple(plant._insertion_order),
            tuple(plant._parameter_defaults.items()),
            plant._COLORED_MIN_STATES,
        ),
    )


def record_settings(plant) -> None:
    """Record the settings of every unit of ``plant`` as built.

    Called by :func:`structure_changed`, so the record is the plant as its
    last structure change left it: an edit after that (``unit.volume = 400``,
    before or after a solve) is seen by :func:`check_settings`. The influents
    are recorded at the next solve, after the plant's clock has re-expressed
    them.

    Parameters
    ----------
    plant : Plant
        The plant whose settings to record.
    """
    cache = plant._solve_cache
    cache.unit_settings = {name: unit_snapshot(unit) for name, unit in plant.units.items()}
    cache.influent_settings = None
    cache.structure = _structure_snapshot(plant)


def _structure_snapshot(plant) -> tuple:
    """The record of what shapes a plant besides its units and influents: its
    connections, its temperature model and the options its programs build in."""
    return (
        tuple((Same(c), snapshot(c.translator)) for c in plant.connections),
        snapshot(plant.temperature_model),
        (plant.recycle_passes, plant.recycle_tol, plant.recycle_max_passes),
    )


def check_structure(plant) -> None:
    """Take an edit of the connections, the temperature model or an option made
    on the attribute itself as the structure change it is.

    ``connect``, ``set_temperature_model`` and the other methods call
    :func:`structure_changed`; an edit of ``plant.connections`` or
    ``plant.recycle_tol = ...`` calls nothing, and is found here by comparing
    them with the record of the last structure change. Called before every
    layout read, since the order of the parameters follows the connections.

    Parameters
    ----------
    plant : Plant
        The plant about to be laid out.
    """
    recorded = plant._solve_cache.structure
    if recorded is not None and recorded != _structure_snapshot(plant):
        structure_changed(plant)


def put_influent(plant, name: str, time_unit: str | None) -> None:
    """Put the influent ``name``, as given, on ``time_unit`` in ``plant.influents``.

    The plant keeps the converted series, and its first solve may be inside a
    caller's ``jax.jit``: converted eagerly, the series holds no value of that
    trace. A feed that is itself traced (a gradient by it) stays so.

    Parameters
    ----------
    plant : Plant
        The plant, with the influent in ``plant._influents_added``.
    name : str
        The influent's name.
    time_unit : str or None
        The clock to put it on; ``None`` for the series' own.
    """
    with jax.ensure_compile_time_eval():
        put = plant._influents_added[name].in_time_unit(time_unit)
    plant.influents[name] = plant._influents_put[name] = put
    record_influent(plant, name)


def record_influent(plant, name: str) -> None:
    """Record an influent as given and as put on the plant's clock, so an edit of
    either is found by :func:`adopt_replaced_influents`."""
    plant._solve_cache.influents_seen[name] = (
        snapshot(plant._influents_added[name]),
        snapshot(plant._influents_put[name]),
    )


def refuse_impossible_settings(plant) -> None:
    """Refuse a unit edited to settings its constructor refuses.

    A setting assigned on a unit (``clarifier.capture_efficiency = 1.25``) skips
    the checks its constructor makes, and the plant would solve it and make or
    lose material. So a unit whose settings are not those its constructor last
    accepted is checked again (:func:`~aquakin.plant.derived.check_constructible`),
    and an unchanged unit costs a comparison. A refused edit is refused at every
    solve and save until it is changed.

    Parameters
    ----------
    plant : Plant
        The plant about to be solved or saved.

    Raises
    ------
    ValueError
        If a unit's constructor refuses its settings.
    """
    accepted = plant._solve_cache.accepted
    for name, unit in plant.units.items():
        settings = (type(unit), fields_snapshot(unit))
        if accepted.get(name) == settings:
            continue
        check_constructible(unit)
        accepted[name] = settings
        plant._solve_cache.accepted_parameters = None


def check_settings(plant) -> None:
    """Drop the compiled programs if a unit or influent was edited in place.

    A compiled solve bakes in each unit's settings (a volume that is not a
    parameter, a condition) and the influents, and no key holds them. So every
    solve compares them with the record (:func:`record_settings`, and the
    influents of the last solve): on a difference the plant's programs are
    dropped and, if it shared them, it stops sharing and withdraws what it
    published (:meth:`SolveCache.invalidate`), so the edit is solved as if the
    plant had been built that way, and no other plant of its spec receives it.
    The new settings become the record. A unit with no record yet (added since,
    by the plant itself) is recorded as it is.

    Seen (:func:`~aquakin.plant.derived.snapshot`): a unit setting or an
    influent replaced by assignment, an item of a dict or list setting, an entry
    of an array or a field of a setting object (a settling model) changed in
    place, a unit replaced in ``plant.units``. Not seen: a change inside a model,
    or of a private attribute. What a unit derives from its settings through
    :func:`~aquakin.plant.derived.derived` follows the same edits on its own.

    Parameters
    ----------
    plant : Plant
        The plant about to be solved, its clock resolved.
    """
    refuse_lost_group_edits(plant)
    refuse_ignored_influent_temperature(plant)
    refuse_impossible_settings(plant)
    cache = plant._solve_cache
    units = {name: unit_snapshot(unit) for name, unit in plant.units.items()}
    influents = snapshot(plant.influents)
    recorded = {name: cache.unit_settings.get(name, snap) for name, snap in units.items()}
    edited = recorded != units or (
        cache.influent_settings is not None and cache.influent_settings != influents
    )
    if edited:
        plant_edited(plant)
    cache = plant._solve_cache  # a new one, when a compiled plant held the last
    cache.unit_settings = units
    cache.influent_settings = influents


def adopt_replaced_influents(plant) -> None:
    """Take an influent replaced in ``plant.influents`` as the one given, and
    refuse one deleted from it.

    ``add_influent`` keeps the series it was given (``_influents_added``, which
    the plant's clock re-expresses and a spec writes) and puts a copy on the
    plant's clock in ``plant.influents`` (``_influents_put``, the copy it last
    put there). An entry of ``plant.influents`` that is not that copy was
    replaced by the caller: it becomes the given series, so the clock
    resolution re-expresses it and a spec writes it, and the plant's programs
    are dropped and it stops sharing them (:meth:`SolveCache.invalidate`), as
    for any edit. An entry with a field assigned (``plant.influents["feed"].Q =
    ...``) is taken the same way, and one assigned on the series the caller gave
    is put on the plant's clock again. Before the first solve nothing else would see the
    replacement (:func:`check_settings` compares the influents only from the
    first solve on), and the clock resolution would put the given series back.

    A deleted entry is refused: its feed is still wired to its inlet, and the
    clock resolution would put the given series back, so the solve would apply
    a feed the caller removed. A feed is removed with ``Plant.remove_influent``,
    which takes its wiring too.

    Parameters
    ----------
    plant : Plant
        The plant whose influents to check.

    Raises
    ------
    WiringError
        If an influent added with ``add_influent`` was deleted from
        ``plant.influents``.
    """
    deleted = [name for name in plant._influents_put if name not in plant.influents]
    if deleted:
        name = deleted[0]
        raise WiringError(
            f"The influent {name!r} was deleted from plant.influents, but it is still "
            f"wired to the plant, so a solve or a saved spec would still feed it. "
            f"Remove a feed with plant.remove_influent({name!r}) instead."
        )
    seen = plant._solve_cache.influents_seen
    edited = False
    for name, put in list(plant._influents_put.items()):
        series = plant.influents[name]
        given = plant._influents_added[name]
        as_given, as_put = seen[name]
        if series is not put or snapshot(series) != as_put:
            series.recheck()
            plant._influents_added[name] = plant._influents_put[name] = series
        elif snapshot(given) != as_given:
            given.recheck()
        else:
            continue
        record_influent(plant, name)
        plant._time_unit_key = None  # so it is put on the plant's clock again
        edited = True
    if edited:
        plant_edited(plant)


def structure_changed(plant) -> None:
    """Drop everything a :class:`Plant` derived from its flowsheet structure.

    Bound onto ``Plant`` as ``_structure_changed`` and called by every method
    that adds a unit, a connection or a wired influent, so a plant edited after
    a solve is solved, read and differentiated as if it had been built that
    way. It clears the compiled solves and kernels (:meth:`SolveCache.invalidate`),
    the colored-Jacobian builders, the recycle map-constancy verdicts, the
    per-unit parameter slices, the one-time recycle diagnostics and the
    settled-structure guard; the state layout, topology and clock
    are rebuilt by ``Plant._build_state_layout`` on every solve anyway. A new
    memo derived from the structure is cleared here, not by each mutator.

    Parameters
    ----------
    plant : Plant
        The plant whose structure changed.
    """
    plant_edited(plant)
    record_settings(plant)
    plant._params_unit_cache = None
    plant._checked_once = set()
    plant._structure_settled = False


def settle_structure(plant) -> None:
    """Derive what a :class:`Plant`'s flowsheet implies, once per structure.

    Bound onto ``Plant`` as ``_settle_structure``. Adds the PI controllers a
    closed-loop ``Aeration`` or a feedback ``DosingUnit`` needs and sorts the
    units into their evaluation order, as the first solve does, so the parameter
    layout read before a solve is the one the solve uses: the derived
    controllers' setpoints are in it, and each unit's parameter block is where it
    will stay. The controllers are checked against the units' loops at every
    call, so a loop edited in place re-derives them (a structure change);
    the order is then sorted again, once per structure (:func:`structure_changed`
    clears the guard).

    Parameters
    ----------
    plant : Plant
        The plant whose structure to settle.
    """
    check_structure(plant)
    plant._materialize_control_loops()
    if plant._structure_settled:
        return
    plant._finalize_topology()
    plant._structure_settled = True
