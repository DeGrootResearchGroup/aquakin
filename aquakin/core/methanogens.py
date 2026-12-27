"""Whether a digester's methane-producing populations are growing.

A digester whose methane producers have stopped growing has failed, though its
steady state looks like any other: the acids they would consume accumulate and
the pH falls (issue #1851). This module finds those populations from what a
model already declares, and tells whether they grow at a state, so a steady
solver can warn.

**Which populations.** Methane is the species whose declared composition
carries COD and carbon in methane's ratio, 12 g C per 64 g COD (an organic acid
or a sugar carries twice as much carbon per COD, and hydrogen and carbon
dioxide carry one of the two only). A methane producer is a declared population
whose biomass a process forms while it forms methane in the liquid. A model
without a composition table has no methane by this rule, and is never checked.

**Where.** Only where methane is the reactor's job: a digester, which carries a
methane gas phase (:func:`has_methane_gas_phase`, or a plant unit with a gas
headspace). A model run through a whole plant has its methane producers absent
from every aerobic tank, rightly, so requiredness belongs to the reactor, not to
the model; and a model with no methane (the activated sludge models) has no
methane producers at all, so a washed-out nitrifier never trips this check.

**When a population is not growing.** Either its biomass is below
:data:`~aquakin.core.populations.WASHED_OUT_FRACTION` of the largest declared
biomass at the state, or the processes forming it run at less than
:data:`GROWTH_TO_DECAY_FLOOR` of those destroying it. A healthy digester's
producers grow at three to seven times their decay; a starved later stage at
about a tenth (in ADM1-type models decayed biomass returns as substrate, so the
ratio does not fall further); an inhibited one at 1e-3 or less. The
measurements are on issue #1851.

**A known false alarm.** Fed acetate alone, a healthy ADM1 digester keeps its
hydrogen users alive at 0.0006 of its largest biomass, below the size floor:
nothing in the feed makes the hydrogen they live on. The message says so (#2090).
"""

from __future__ import annotations

import warnings
import weakref
from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.populations import WASHED_OUT_FRACTION, Population
from aquakin.core.positivity import limited_rates
from aquakin.core.rate_inputs import check_rate_inputs
from aquakin.core.tracing import is_traced
from aquakin.utils.composition import composition_table
from aquakin.utils.user_frames import USER_CALL_SKIP

#: Methane's carbon per COD, g C / g COD: one mole carries 12 g C and 64 g COD.
METHANE_C_PER_COD = 12.0 / 64.0

#: How close a species' C/COD must be to methane's to be taken as methane. The
#: next most reduced carbon a model carries, methanol, has 0.25.
METHANE_RATIO_RTOL = 0.01

#: A methane producer whose forming processes run below this fraction of its
#: destroying ones is not growing. The healthy and starved digesters measured on
#: #1851 stay above 0.1, the inhibited ones below 2.3e-3.
GROWTH_TO_DECAY_FLOOR = 1.0 / 30.0


class MethanogensNotGrowingWarning(UserWarning):
    """A digester's returned steady state has a methane-producing population
    that is not growing: washed out, or formed far slower than it decays."""


#: How far (degrees, kelvin or Celsius alike) a digester may run from its model's
#: default temperature before kinetics that do not follow the temperature are
#: worth a warning. Mesophilic digesters run at about 30 to 40 °C.
DIGESTER_TEMPERATURE_MARGIN = 5.0

#: How far below its default temperature (degrees) a model's growth rates are
#: probed to tell whether they follow the temperature.
TEMPERATURE_PROBE = 10.0

#: A growth rate that changes by less than this fraction between the two
#: temperatures does not follow the temperature.
UNCHANGED_RATE_RTOL = 0.01


class DigesterTemperatureWarning(UserWarning):
    """A digester runs well away from the temperature its model's kinetic
    constants hold at, and the kinetics do not follow the temperature."""


def methane_species(model) -> tuple[str, ...]:
    """The species of ``model`` that are methane, by their declared composition.

    Parameters
    ----------
    model : CompiledModel

    Returns
    -------
    tuple of str
        Every species whose COD and carbon content are in methane's ratio
        (:data:`METHANE_C_PER_COD`), in any phase. Empty for a model without a
        composition table.
    """
    try:
        table = composition_table(model)
    except KeyError:
        return ()
    found = []
    for name, content in table.items():
        cod, carbon = content.get("COD", 0.0), content.get("C", 0.0)
        if (
            cod > 0.0
            and abs(carbon / cod - METHANE_C_PER_COD) <= METHANE_RATIO_RTOL * METHANE_C_PER_COD
        ):
            found.append(name)
    return tuple(found)


def has_methane_gas_phase(model) -> bool:
    """Whether ``model`` carries methane in a gas phase of its own, as a
    digester model with its headspace in the state does (adm1)."""
    return any(model.species_phases.get(s) == "gas" for s in methane_species(model))


def methane_producers(model) -> tuple[Population, ...]:
    """The declared populations whose growth forms methane in the liquid.

    Found once per model object (:func:`_per_model`), as the check reads them
    on every steady state.

    Parameters
    ----------
    model : CompiledModel

    Returns
    -------
    tuple of Population
        Each population a process forms (a positive coefficient on its
        biomass) while it forms a liquid methane species, in declaration order.
    """
    return _per_model(model).producers


def _find_producers(model) -> tuple[Population, ...]:
    """As :func:`methane_producers`, found from the model."""
    liquid = [
        model.species_index[s]
        for s in methane_species(model)
        if model.species_phases.get(s) != "gas"
    ]
    if not liquid:
        return ()
    stoich = np.asarray(model.compute_stoich(model.default_parameters()))
    forms_methane = (stoich[:, liquid] > 0.0).any(axis=1)
    return tuple(
        p
        for p in model.populations
        if ((stoich[:, model.species_index[p.biomass]] > 0.0) & forms_methane).any()
    )


@dataclass(frozen=True)
class NotGrowing:
    """A methane producer that is not growing at a state.

    Attributes
    ----------
    population, biomass : str
        The population and its biomass species.
    amount : float
        Its biomass.
    growth_to_decay : float or None
        Its forming processes' rate over its destroying ones'; ``None`` when it
        has washed out (below the size floor), where the ratio of two vanishing
        rates says nothing.
    """

    population: str
    biomass: str
    amount: float
    growth_to_decay: float | None

    def describe(self) -> str:
        """The finding as a message states it."""
        if self.growth_to_decay is None:
            return (
                f"{self.population} has washed out ({self.biomass} is {self.amount:.3g}, below "
                f"{WASHED_OUT_FRACTION:g} of the largest biomass)"
            )
        return f"{self.population} is not growing (it forms at {self.growth_to_decay:.2g} of its decay)"


def not_growing_producers(model, C, params, conditions, loc_idx=0) -> list[NotGrowing]:
    """The methane producers of ``model`` that are not growing at ``C``.

    The rates are evaluated by one compiled program per model
    (:func:`_per_model`), so a repeated check costs a call of it, not an
    eager evaluation of the model's rates and pH solve.

    Parameters
    ----------
    model : CompiledModel
    C : array_like
        Concentrations, shape ``(n_species,)``; concrete.
    params : array_like
        The model's parameter vector.
    conditions : dict
        The condition arrays the rates are evaluated at.
    loc_idx : int, optional
        The location in ``conditions``.

    Returns
    -------
    list of NotGrowing
        One per producer below the size floor or :data:`GROWTH_TO_DECAY_FLOOR`.
    """
    if not methane_producers(model):
        return []
    return _not_growing(model, _growth_at(model, C, params, conditions, loc_idx))


@dataclass(frozen=True)
class _Growth:
    """What the check reads at a state, from one call of :func:`_growth_kernel`.

    Attributes
    ----------
    amounts, growth, decay : numpy.ndarray
        Each methane producer's biomass and the summed rates of the processes
        forming and destroying it, in :func:`methane_producers` order.
    largest : float
        The largest declared biomass.
    pH : float or None
        As :func:`state_pH`.
    """

    amounts: np.ndarray
    growth: np.ndarray
    decay: np.ndarray
    largest: float
    pH: float | None


def _not_growing(model, at: _Growth) -> list[NotGrowing]:
    """The producers of ``model`` that ``at`` finds not growing."""
    found = []
    for i, pop in enumerate(methane_producers(model)):
        amount, growth, decay = float(at.amounts[i]), at.growth[i], at.decay[i]
        if not amount > WASHED_OUT_FRACTION * at.largest:
            found.append(NotGrowing(pop.name, pop.biomass, amount, None))
        elif growth < GROWTH_TO_DECAY_FLOOR * decay:
            found.append(NotGrowing(pop.name, pop.biomass, amount, float(growth / decay)))
    return found


def _growth_at(model, C, params, conditions, loc_idx) -> _Growth:
    """Evaluate :func:`_growth_kernel` of ``model`` at a concrete point."""
    C = jnp.asarray(C, dtype=float)
    check_rate_inputs(model, C, params, conditions, loc_idx)
    amounts, growth, decay, largest, pH = _per_model(model).kernel(C, params, conditions, loc_idx)
    return _Growth(
        np.asarray(amounts),
        np.asarray(growth),
        np.asarray(decay),
        float(largest),
        None if pH is None else float(pH),
    )


@dataclass(frozen=True)
class _ModelCheck:
    """What the check needs of one model: its methane producers and the
    compiled program that reads their growth (:func:`_growth_kernel`)."""

    producers: tuple[Population, ...]
    kernel: Callable


# ``id(model) -> (weakref to the model, _ModelCheck)``; an entry is dropped
# when its model is collected, so an ``id`` is never reused for another model.
_PER_MODEL: dict[int, tuple[weakref.ref, _ModelCheck]] = {}


def _per_model(model) -> _ModelCheck:
    """The :class:`_ModelCheck` of ``model``, built on its first use.

    Kept per model object, as the solver caches key a model by identity (a
    ``CompiledModel`` is not changed after it is first solved). Everything a
    plant edit can change (the state, parameters, conditions and location) is
    an argument of the kernel, so an edited plant is checked as edited without
    a new compile.
    """
    entry = _PER_MODEL.get(id(model))
    if entry is not None:
        return entry[1]
    producers = _find_producers(model)
    check = _ModelCheck(producers, jax.jit(_growth_kernel(model, producers)))
    key = id(model)
    _PER_MODEL[key] = (weakref.ref(model, lambda _ref: _PER_MODEL.pop(key, None)), check)
    return check


def _growth_kernel(model, producers) -> Callable:
    """The function the check compiles for ``model``.

    Parameters
    ----------
    model : CompiledModel
    producers : tuple of Population
        Its methane producers (:func:`methane_producers`).

    Returns
    -------
    callable
        ``kernel(C, params, conditions, loc_idx) -> (amounts, growth, decay,
        largest, pH)``: as the fields of :class:`_Growth`, as arrays.
    """
    biomass = np.asarray([model.species_index[p.biomass] for p in producers], dtype=int)
    every_biomass = np.asarray(
        [model.species_index[p.biomass] for p in model.populations], dtype=int
    )

    # The kernel reaches the model through a weak reference, so the cache
    # entry holding it does not keep the model alive: the model is called
    # only while a check of it runs.
    ref = weakref.ref(model)

    def kernel(C, params, conditions, loc_idx):
        live = ref()
        assert live is not None, "a model is checked only while it is alive"
        stoich = live.compute_stoich(params)
        rates = limited_rates(live, live.rates(C, params, conditions, loc_idx), stoich, C)
        flux = stoich[:, biomass] * rates[:, None]
        growth = jnp.where(flux > 0.0, flux, 0.0).sum(axis=0)
        decay = -jnp.where(flux < 0.0, flux, 0.0).sum(axis=0)
        pH = _pH(live, C, params, conditions, loc_idx)
        return C[biomass], growth, decay, C[every_biomass].max(), pH

    return kernel


def _pH(model, C, params, conditions, loc_idx):
    """The pH the rates of ``model`` see at ``C`` (traceable); ``None`` when
    the model neither derives one nor is given one as a condition."""
    fn = model.derived_condition_fn
    derived = fn(C, params, conditions, loc_idx) if fn is not None else {}
    if "pH" in derived:
        return jnp.ravel(jnp.asarray(derived["pH"]))[0]
    if "pH" in conditions:
        return jnp.ravel(jnp.asarray(conditions["pH"]))[loc_idx]
    return None


def state_pH(model, C, params, conditions, loc_idx=0) -> float | None:
    """The pH the rates of ``model`` see at ``C``: derived from the state where
    the model computes it, else its ``pH`` condition; ``None`` without either."""
    pH = _pH(model, C, params, conditions, loc_idx)
    return None if pH is None else float(pH)


def warn_not_growing_producers(what: str, places, stacklevel: int = 2) -> None:
    """Warn with :class:`MethanogensNotGrowingWarning` when a methane producer
    is not growing in a returned state.

    Parameters
    ----------
    what : str
        The result, as the message names it (``"plant steady state"``).
    places : iterable of (str, CompiledModel, array_like, array_like, dict, int)
        ``(where, model, C, params, conditions, loc_idx)`` for each digester in
        the result: where it is as the message names it (``"unit 'digester'"``,
        ``"cell 2"``), its model, state, parameters, condition arrays and
        location. Nothing is checked when a state or parameter vector is traced.
    stacklevel : int
        As :func:`warnings.warn`, counted from the caller.
    """
    places = list(places)
    if any(is_traced(C) or is_traced(params) for _, _, C, params, _, _ in places):
        return
    parts = []
    for where, model, C, params, conditions, loc in places:
        if not methane_producers(model):
            continue
        growth = _growth_at(model, C, params, conditions, loc)
        found = _not_growing(model, growth)
        if found:
            at = f"in {where}" + (f" (pH {growth.pH:.2f})" if growth.pH is not None else "")
            parts.append(f"{at}, " + "; ".join(f.describe() for f in found))
    if not parts:
        return
    warnings.warn(
        f"The {what} has methane-producing populations that are not growing: {'; '.join(parts)}. "
        "They form little or no methane there, as in a digester that has failed. Check the feed "
        "first (its nitrogen, and the inert nitrogen content N_I if the feed was built from "
        "measurements), then the starting state: a steady solve started without them, and fed "
        "none, can only find this state. A feed without sugars, amino acids or fatty acids, such "
        "as acetate alone, gives hydrogen users little to live on: if only they are named, and "
        "the gas and the pH are as they should be, the digester is healthy.",
        MethanogensNotGrowingWarning,
        stacklevel=stacklevel + 1,
    )


#: ``temperature_blind_producers`` of each model asked about, by ``id``: a weak
#: reference to the model, what the answer was worked out from, and the answer.
#: The rates run uncompiled, which takes most of a second, and a plant asks at
#: every solve.
_BLIND: dict[int, tuple] = {}


def temperature_blind_producers(model) -> tuple[Population, ...]:
    """The methane producers of ``model`` whose growth does not follow the
    temperature.

    Read from the rates rather than from the declared temperature corrections,
    so a model that writes its temperature factor in the rate expressions counts
    as following the temperature. The growth rates are compared at the model's
    default state and parameters, between its default ``T`` and
    :data:`TEMPERATURE_PROBE` below it, so the answer belongs to the model and is
    worked out once, and again if its defaults are edited. It is per population
    because one can change for another reason: in ``adm1`` the acid constant of
    ammonium follows ``T``, so less free ammonia inhibits the acetate consumers
    of a cooler digester, though no kinetic constant changes.

    Parameters
    ----------
    model : CompiledModel
        A model with a ``T`` condition.

    Returns
    -------
    tuple of Population
        Each producer whose growth changes by less than
        :data:`UNCHANGED_RATE_RTOL`. One that does not grow at the default state
        is left out: it cannot be compared.
    """
    C, params = model.default_concentrations(), model.default_parameters()
    default = model.default_conditions()
    defaults = (C, params, *(default.fields[k] for k in sorted(default.fields)))
    basis = tuple(np.asarray(v).tobytes() for v in defaults)
    known = _BLIND.get(id(model))
    if known is not None and known[0]() is model and known[1] == basis:
        return known[2]
    stoich = np.asarray(model.compute_stoich(params))
    T = float(np.asarray(default.fields["T"]).ravel()[0]) - TEMPERATURE_PROBE
    cooler, reference = (
        np.asarray(model.rates(C, params, conditions.fields, 0))
        for conditions in (default.with_(T=T), default)
    )
    blind = []
    for pop in methane_producers(model):
        forms = np.maximum(stoich[:, model.species_index[pop.biomass]], 0.0)
        growth = float(forms @ reference)
        if growth > 0.0 and abs(float(forms @ cooler) / growth - 1.0) < UNCHANGED_RATE_RTOL:
            blind.append(pop)
    key = id(model)
    _BLIND[key] = (weakref.ref(model, lambda _: _BLIND.pop(key, None)), basis, tuple(blind))
    return tuple(blind)


def temperature_blind_digesters(places) -> str | None:
    """What :class:`DigesterTemperatureWarning` says about the digesters that run
    more than :data:`DIGESTER_TEMPERATURE_MARGIN` from their model's default
    ``T`` while a methane producer's growth does not follow the temperature.

    Parameters
    ----------
    places : iterable of (str, CompiledModel, dict, int)
        ``(where, model, conditions, loc_idx)`` for each digester: where it is
        as the message names it, its model, the condition arrays its rates run
        at and the location in them. One whose ``T`` is traced is skipped.

    Returns
    -------
    str or None
        The message, ``None`` when there is nothing to say.
    """
    parts = []
    for where, model, conditions, loc in places:
        default = model.default_conditions().fields
        if "T" not in default or "T" not in conditions or is_traced(conditions["T"]):
            continue
        reference = float(np.asarray(default["T"]).ravel()[0])
        running = np.asarray(conditions["T"], dtype=float).ravel()
        T = float(running[loc if running.size > 1 else 0])
        if abs(T - reference) <= DIGESTER_TEMPERATURE_MARGIN:
            continue
        blind = temperature_blind_producers(model)
        if blind:
            names = ", ".join(p.name for p in blind)
            parts.append(
                f"{where} runs at T = {T:g}, but the growth of its methane producers ({names}) is "
                f"that of T = {reference:g} in model '{model.name}'"
            )
    if not parts:
        return None
    return (
        f"A digester's biology does not follow its temperature: {'; '.join(parts)}. A real "
        "digester slows down outside its usual range, and can fail. Set the rate constants for the "
        "temperature yourself, or do not read the result as one for that temperature. This "
        "check does not see rate constants you set; once you have, silence it with "
        "warnings.filterwarnings('ignore', category=aquakin.DigesterTemperatureWarning)."
    )


def warn_temperature_blind_digesters(places) -> None:
    """Warn with :class:`DigesterTemperatureWarning` what
    :func:`temperature_blind_digesters` finds in ``places``, attributed to the
    first line outside this package."""
    message = temperature_blind_digesters(places)
    if message:
        warnings.warn(
            message,
            DigesterTemperatureWarning,
            stacklevel=2,
            skip_file_prefixes=USER_CALL_SKIP,
        )
