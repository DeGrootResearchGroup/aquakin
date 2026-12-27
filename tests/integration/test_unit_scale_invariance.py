"""A result does not depend on the unit a model writes its amounts in (#1611,
step 1).

:func:`~tests.model_variants.with_amounts_in_smaller_units` declares a shipped
model's amounts (masses, amounts of substance) in a unit a thousand times
smaller (``g_COD/m3`` -> ``mg_COD/m3``, ``mol/L`` -> ``mmol/L``) and converts
every number declared in such a unit with the library's own unit reader. The
variant describes the same system, so:

- with **every** amount rescaled, the states are a thousand times larger and so
  is the reaction term, a batch solve's trajectory and every outlet of every
  catalogue unit; everything stated in grams (a component's content, a
  measured channel, a mass balance, sludge production) is unchanged;
- with **one currency** rescaled (TSS), the model mixes units the way a user's
  model can (its particulates in g COD, its lumped TSS in mg TSS): the TSS
  states and the TSS parameters (g TSS per g COD) are a thousand times larger,
  the rest unchanged, and every result is the same, species by species;
- with **COD alone** rescaled, a content per gram of COD (``i_XB``, g N per
  g COD) is declared per mg COD and read in that unit by the composition and
  the stoichiometry alike (#1711), so every content and channel is unchanged
  and the nitrogen and phosphorus balances find what the model's find. The
  oxygen and nitrate demands are numbers relating COD to O2 or N, which do
  not follow a unit, so the variant's COD balance is broken and the audit must
  say so; its kinetics are not compared.

A result that changes was decided by the unit a number is written in, which is
what #1643 (the IFAS film seeded at a density read in the model's unit) and
#1644 (sludge production weighing converted states by unconverted weights)
did. A model is refused by what it declares
(:func:`~tests.model_variants.amount_scaling_refusal`): a block of amounts
written without a unit, a rate it acknowledges is not in its declared units,
or a parameter with no unit.

**What surrounds a solve** (#1985, step 1): :mod:`tests.unit_cases` holds a case
for each public calculation, on one small problem whose every coefficient
between COD and N is a parameter with a unit. Here each runs with every amount
rescaled, and with the COD alone. The figures read from an activated-sludge
plant also run on a plant whose feed and settler are in smaller units than its
reactor. As for the clock, a public name with no case, test or reason fails.

Tolerances: the reaction term and the static figures are one evaluation of the
same arithmetic scaled by powers of ten, so ``1e-12``. A solve on states a
thousand times larger takes its own steps, so it agrees to a decade above the
solver's ``rtol`` of ``1e-6``, relative to each species' largest value.
"""

import functools
import re

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.core.phases import particulate_species
from aquakin.plant import CSTRUnit, Plant
from aquakin.plant.catalog import unit_kind
from aquakin.plant.clarifier import IdealClarifier
from aquakin.plant.design import sludge_metrics
from aquakin.plant.measures import channel_unit, measure_map
from aquakin.plant.units import UnitsAdvisoryUnit
from aquakin.schema.loader import load_model, shipped_model_data, shipped_model_names
from aquakin.utils.composition import canonical_content
from aquakin.utils.unit_convert import conversion_factor
from tests import unit_cases
from tests.helpers import held_solution
from tests.model_variants import (
    amount_scaling_refusal,
    compiled,
    declares_composition,
    with_amounts_in_smaller_units,
)
from tests.one_unit_plants import CASES, build_case, catalogue_kinds, one_unit_plant
from tests.unit_systems import MIXED_PLANT, SMALLER, SMALLER_COD

#: The factor the states take in the variant.
SCALE = 1000.0
STATIC_RTOL = 1e-12
SOLVE_RTOL = 1e-5
#: The rescaled currency of the mixed-unit variant.
CURRENCY = "TSS"
#: The currency whose variant only what reads a state is compared on.
COD_ONLY = "COD"

MODELS = shipped_model_names()
RESCALABLE = [n for n in MODELS if amount_scaling_refusal(shipped_model_data(n)) is None]
#: The models whose solves run in the fast tier; each other model's batch
#: solve compiles two programs of its own (5 to 30 s), so it runs under slow.
FAST_SOLVES = {"asm1"}
CHANNELS = ("COD", "TKN", "NOx", "TN", "TP", "TSS")
COMPONENTS = ("COD", "N", "P")


@functools.cache
def _pair(name, currency=None):
    """The shipped model and its variant (compiled once per process)."""
    data = shipped_model_data(name)
    return load_model(name), compiled(with_amounts_in_smaller_units(data, currency))



def _scaled_state(original, variant, C):
    """``C`` of ``original`` written in ``variant``'s units, and each species'
    factor: its declared unit converted to the variant's by the library's unit
    reader (a thousand for a rescaled amount, one otherwise)."""
    factor = np.asarray(
        [
            conversion_factor(original.species_units[s], variant.species_units[s])
            for s in original.species
        ]
    )
    return jnp.asarray(np.asarray(C) * factor), factor


def _outcome(f):
    """What ``f()`` returns, or the class of the error it raises."""
    try:
        return f()
    except (KeyError, ValueError) as exc:
        return type(exc)


def test_every_shipped_model_is_rescaled_or_refused_for_what_it_declares():
    """Each shipped model either has a variant that compiles, with every
    nonzero default concentration a thousand times larger, or is refused for
    a reason read from its declarations; at least the ASM family rescales."""
    for name in RESCALABLE:
        original, variant = _pair(name)
        d0 = np.asarray(original.default_concentrations())
        d1 = np.asarray(variant.default_concentrations())
        np.testing.assert_allclose(d1[d0 != 0], SCALE * d0[d0 != 0], rtol=STATIC_RTOL, atol=0)
    assert {"asm1", "asm3"} <= set(RESCALABLE)
    for name in set(MODELS) - set(RESCALABLE):
        assert amount_scaling_refusal(shipped_model_data(name))


def _carries(name, currency) -> bool:
    """Whether a species of the model declares an amount of ``currency``."""
    from tests.model_variants import smaller_amount_unit

    return any(
        smaller_amount_unit(s["units"], currency) != s["units"]
        for s in shipped_model_data(name)["species"]
    )


VARIANTS = [
    (name, currency)
    for name in RESCALABLE
    for currency in (None, CURRENCY)
    if currency is None or _carries(name, currency)
]


@pytest.mark.parametrize(("name", "currency"), VARIANTS)
def test_the_reaction_term_scales_with_the_amounts(name, currency):
    """At the default state, the variant's reaction term is the model's times
    each species' factor (a thousand for a rescaled amount, one otherwise)."""
    original, variant = _pair(name, currency)
    C = original.default_concentrations()
    C1, factor = _scaled_state(original, variant, C)
    term = original.dCdt(C, original.default_parameters(), original.default_conditions().fields, 0)
    scaled = variant.dCdt(C1, variant.default_parameters(), variant.default_conditions().fields, 0)
    np.testing.assert_allclose(scaled, factor * np.asarray(term), rtol=STATIC_RTOL, atol=1e-300)


#: The COD-only variants: every rescalable model with a COD species.
COD_VARIANTS = [(name, COD_ONLY) for name in RESCALABLE if _carries(name, COD_ONLY)]


def _static_cases():
    return [(name, currency) for name, currency in VARIANTS if declares_composition(shipped_model_data(name))]


@pytest.mark.parametrize(
    ("name", "currency"),
    _static_cases() + [c for c in COD_VARIANTS if declares_composition(shipped_model_data(c[0]))],
)
def test_contents_and_channels_do_not_depend_on_the_amount_units(name, currency):
    """The grams of each component (COD, N, P) a state holds, and each measured
    channel's value, are the same in the variant (every amount, the TSS or the COD
    amounts only, rescaled), or refused the same way."""
    original, variant = _pair(name, currency)
    C = original.default_concentrations()
    C1, _ = _scaled_state(original, variant, C)
    for q in COMPONENTS:
        grams = _outcome(lambda m=original, c=C, q=q: float(canonical_content(m, q) @ c))
        scaled = _outcome(lambda m=variant, c=C1, q=q: float(canonical_content(m, q) @ c))
        if isinstance(grams, float):
            assert scaled == pytest.approx(grams, rel=STATIC_RTOL, abs=1e-12), q
        else:
            assert scaled == grams, q
    for channel in CHANNELS:
        value = _outcome(lambda m=original, c=C, ch=channel: _channel(m, c, ch))
        scaled = _outcome(lambda m=variant, c=C1, ch=channel: _channel(m, c, ch))
        if isinstance(value, float):
            assert scaled == pytest.approx(value, rel=STATIC_RTOL, abs=1e-12), channel
        else:
            assert scaled == value, channel


def _channel(model, C, channel) -> float:
    """A measured channel's value at ``C``, in g/m3 of what it measures: read
    in the unit the channel declares (:func:`channel_unit`), then converted."""
    value = float(measure_map(model, [channel]).W[:, 0] @ C)
    unit = channel_unit(model, channel, model.time_unit)
    grams = re.sub(r"(?<![A-Za-z])[kmu]?g(?![a-z])", "g", unit)
    return value * conversion_factor(unit, grams)


def _sludge_plant(model):
    """A CSTR and an ideal clarifier, fed at the model's default state, with the
    effluent and wastage registered: what ``evaluate`` and ``sludge_metrics``
    read sludge from."""
    plant = Plant("sludge", time_unit="d")
    conditions = {name: float(v[0]) for name, v in model.default_conditions().fields.items()}
    plant.add_unit(
        CSTRUnit("r1", model=model, volume=100.0, input_port_names=["inlet"], conditions=conditions)
    )
    plant.add_unit(
        IdealClarifier(
            "clar",
            model=model,
            particulate_species=list(particulate_species(model)),
            underflow_Q=10.0,
            capture_efficiency=0.5,
        )
    )
    plant.connect("r1.out", "clar.inlet")
    plant.add_influent("feed", model.influent(base="defaults", Q=20.0), to="r1")
    plant.register_stream("wastage", "clar.underflow")
    plant.register_stream("effluent", "clar.overflow")
    return plant


#: The sludge cases in the fast tier: one model with every amount rescaled, and
#: one whose lumped TSS alone is (#1644's mixed units). Each case builds and
#: evaluates two plants (5 to 9 s), so the rest run under slow.
FAST_SLUDGE = {("asm1", None), ("asm3", CURRENCY)}


@pytest.mark.parametrize(
    ("name", "currency"),
    [
        c if c in FAST_SLUDGE else pytest.param(*c, marks=pytest.mark.slow)
        for c in _static_cases()
    ],
)
def test_sludge_figures_do_not_depend_on_the_amount_units(name, currency):
    """At a held default state, the sludge production ``evaluate`` reports and
    ``sludge_metrics``' solids inventory, wastage and SRT are the same in the
    variant: they are in kg and d whatever unit the model's amounts are in."""
    figures = {}
    for which, model in zip(("original", "variant"), _pair(name, currency), strict=True):
        plant = _sludge_plant(model)
        sol = held_solution(plant, 2)
        m = sludge_metrics(
            plant, sol, effluent_port="clar.overflow", waste_port="clar.underflow", substrate="COD"
        )
        figures[which] = {
            "production": plant.evaluate(sol).sludge["production"],
            "inventory": m.solids_inventory,
            "wasted": m.solids_wasted,
            "SRT": m.SRT,
        }
    for key, value in figures["original"].items():
        assert figures["variant"][key] == pytest.approx(value, rel=STATIC_RTOL), key


@pytest.mark.parametrize(
    ("name", "currency"),
    [
        v if v[0] in FAST_SOLVES and v[1] is None else pytest.param(*v, marks=pytest.mark.slow)
        for v in VARIANTS
    ],
)
def test_a_batch_solve_scales_with_the_amounts(name, currency):
    """A day's batch solve from the default state: the variant's trajectory is
    the model's times each species' factor, to the solves' accuracy."""
    original, variant = _pair(name, currency)
    _, species_factor = _scaled_state(original, variant, original.default_concentrations())
    t = jnp.linspace(0.0, 1.0, 5)
    runs = []
    for model, factor in ((original, 1.0), (variant, species_factor)):
        reactor = aquakin.BatchReactor(model, model.default_conditions())
        span = (0.0, 1.0) if model.time_unit == "d" else (0.0, 60.0)
        runs.append(np.asarray(reactor.solve(model.default_concentrations(), span, t * span[1]).C) / factor)
    scale = np.maximum(np.max(np.abs(runs[0]), axis=0), 1e-12)
    np.testing.assert_allclose(runs[1] / scale, runs[0] / scale, rtol=0, atol=SOLVE_RTOL)


# --- every catalogue unit, on ASM1 with its amounts rescaled ---------------------

#: The shipped model the catalogue cases are written on.
CATALOGUE_MODEL = "asm1"
#: Kinds whose two solves took over 12 s (as in test_unit_clock_invariance).
SLOW = {
    "activated_sludge_tank", "clarifier", "ideal_clarifier", "ifas", "sbr",
    "setpoint_splitter", "splitter", "thickener", "threshold_splitter",
}  # fmt: skip


def _settings_in_smaller_amounts(kind: str) -> dict:
    """The kind's case settings with each concentration a setting holds (a
    composition, a reagent's composition, by its catalogue type) in the
    variant's units."""
    by_name = {s.name: s for s in unit_kind(kind).settings}
    out = dict(CASES[kind])
    for name, value in CASES[kind].items():
        kind_of = by_name[name].type
        if kind_of in ("species_values", "scheduled_species_values") and isinstance(value, dict):
            out[name] = {s: v * SCALE for s, v in value.items()}
        elif kind_of == "reagent" and isinstance(value, dict) and "composition" in value:
            out[name] = {**value, "composition": {s: v * SCALE for s, v in value["composition"].items()}}
    return out


def _advisories(plant) -> int:
    """How many units-advisories the plant's units declare: settings read in a
    unit of the plant's without conversion (:class:`UnitsAdvisoryUnit`)."""
    return sum(
        len(unit.units_advisories(plant.time_unit))
        for unit in plant.units.values()
        if isinstance(unit, UnitsAdvisoryUnit)
    )


def _catalogue_cases():
    """The kinds on ASM1, but those whose rescaled plant declares a units
    advisory the plain one does not: a unit that says it reads a setting in its
    species' unit without converting it (an aerated zone's ``do_sat``, by the
    convention #1479 chose and every solve warns of), so it is not meant to
    be invariant until the user sets that setting in the new unit."""
    _, variant = _pair(CATALOGUE_MODEL)
    cases = []
    for kind in catalogue_kinds():
        settings = CASES[kind]
        built_on = settings.get("model") or (settings.get("reagent") or {}).get("model")
        if built_on != CATALOGUE_MODEL:
            continue  # a unit on another model (ADM1, the plant-wide model)
        if not list(build_case(kind).output_ports):
            continue  # a controller or a sensor: no outlet to compare
        plain = one_unit_plant(kind).plant
        scaled = one_unit_plant(
            kind, settings=_settings_in_smaller_amounts(kind), models={CATALOGUE_MODEL: variant}
        ).plant
        if _advisories(scaled) > _advisories(plain):
            continue
        cases.append(pytest.param(kind, marks=pytest.mark.slow) if kind in SLOW else kind)
    return cases


@pytest.mark.parametrize("kind", _catalogue_cases())
def test_every_catalogue_unit_scales_its_outlets_with_the_amounts(kind):
    """The kind's one-unit plant on ASM1 and on ASM1 with its amounts rescaled
    (its settings' concentrations with them), solved for a day: every outlet
    carries the same flow and temperature and a thousand times the
    concentrations, to the solves' accuracy."""
    _, variant = _pair(CATALOGUE_MODEL)
    t = jnp.linspace(0.0, 1.0, 9)
    plain = one_unit_plant(kind)
    scaled = one_unit_plant(
        kind, settings=_settings_in_smaller_amounts(kind), models={CATALOGUE_MODEL: variant}
    )
    on_plain = plain.plant.solve(t_span=(0.0, 1.0), t_eval=t)
    on_scaled = scaled.plant.solve(t_span=(0.0, 1.0), t_eval=t)
    for outlet in plain.outlets:
        a, b = plain.plant.stream(on_plain, outlet), scaled.plant.stream(on_scaled, outlet)
        scale = np.maximum(np.max(np.abs(np.asarray(a.C)), axis=0), 1e-12)
        np.testing.assert_allclose(
            np.asarray(b.C) / SCALE / scale,
            np.asarray(a.C) / scale,
            rtol=0,
            atol=SOLVE_RTOL,
            err_msg=f"{kind}: {outlet} concentrations",
        )
        np.testing.assert_allclose(np.asarray(b.Q), np.asarray(a.Q), rtol=SOLVE_RTOL)


def _findings(model, quantity) -> set:
    """The reactions the conservation audit reports for ``quantity``."""
    return {r for r, q, _ in model.check_conservation(quantities=[quantity])}


@pytest.mark.parametrize(("name", "currency"), COD_VARIANTS)
def test_rescaling_cod_alone_keeps_the_element_balances_and_breaks_the_cod_one(name, currency):
    """With COD alone rescaled, the audit finds in each element balance (N, P)
    what it finds in the model's, the contents per g COD being read in their
    declared units; and it reports a COD imbalance the model does not have,
    since a reaction's oxygen demand per g COD is a number, now a thousand
    times too small. Before #1711 the composition read contents as written and
    the audit reported nothing either way."""
    original, variant = _pair(name, currency)
    for quantity in ("N", "P"):
        assert _findings(variant, quantity) == _findings(original, quantity), quantity
    assert _findings(variant, "COD") - _findings(original, "COD")


# --- what surrounds a solve -----------------------------------------------------

#: Two decades above the ``rtol`` of ``1e-9`` the cases' solves are given (one for
#: the activated-sludge plant's ``1e-8``).
CASE_RTOL = 1e-7


def _amount_systems(case):
    systems = {s.name: s for s in (SMALLER, SMALLER_COD, MIXED_PLANT)}
    name = next(n for n, c in unit_cases.CASES.items() if c is case)
    return [systems[n] for n in case.amounts if (name, n) not in unit_cases.AMOUNTS_AWAITING]


@pytest.mark.parametrize("pairs", unit_cases.grouped(_amount_systems))
def test_a_calculation_gives_the_same_answer_in_other_amount_units(pairs):
    assert unit_cases.disagreements(pairs, CASE_RTOL) == []
