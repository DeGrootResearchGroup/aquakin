"""Suspended solids missing from a plant's figures are named: a feed or reagent
that leaves out a model's solids state, a particulate no TSS counts, and a
stream whose two readings of its solids differ (#2019, #1890, #2011, #2020)."""

import re
from contextlib import nullcontext

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import (
    CSTRUnit,
    DosingUnit,
    EvaluationSettings,
    IdealClarifier,
    InfluentExpression,
    InfluentSeries,
    Limit,
    Plant,
    Reagent,
    SetpointSplitter,
    check_limit,
)
from aquakin.plant.charts import limit_chart
from aquakin.plant.performance import evaluate_streams
from aquakin.plant.spec import check_spec
from aquakin.schema.loader import load_model_from_file
from aquakin.schema.model_spec import ModelFileWarning
from tests.helpers import held_solution
from tests.one_unit_plants import CASES, catalogue_kinds, one_unit_plant


def left_out(model):
    # Imported here so the other tests also run on code without the module.
    from aquakin.plant.solids_check import left_out_particulates

    return left_out_particulates(model)

#: g COD/m³ of each particulate in the feed; by ASM3's own TSS factors
#: 0.75*30 + 0.75*120 + 0.9*10 = 121.5 g TSS/m³.
SOLIDS = {"XI": 30.0, "XS": 120.0, "XH": 10.0}
TSS_LIMIT = Limit("effluent", "TSS", 20.0)


def _plant(model, feed, *, reagent=None):
    """A tank, an ideal clarifier and a recycle, with its streams named."""
    plant = Plant("works", time_unit="d")
    plant.add_unit(CSTRUnit("tank", model, 3000.0, ["fresh", "ras"], conditions={"T": 293.15}))
    source = "tank"
    if reagent is not None:
        plant.add_unit(DosingUnit("dose", reagent, flow=1.0))
        plant.connect("tank", "dose")
        source = "dose"
    solids = [s for s in model.species if model.species_phases[s] == "particulate"]
    plant.add_unit(
        IdealClarifier("clarifier", model, underflow_Q=3100.0, particulate_species=solids)
    )
    plant.add_unit(SetpointSplitter("split", model, {"ras": 3000.0}, remainder_port="waste"))
    plant.add_influent("feed", feed, to="tank.fresh")
    plant.connect(source, "clarifier")
    plant.connect("clarifier.underflow", "split")
    plant.connect("split.ras", "tank.ras")
    plant.register_stream("effluent", "clarifier.overflow")
    plant.register_stream("wastage", "split.waste")
    return plant


def _held(plant, **tank):
    """A solution holding ``tank``'s contents (zero where not named)."""
    model = plant.units["tank"].model
    plant.check()
    y0 = plant.initial_state(overrides={"tank": model.concentrations(tank, base="zero")})
    return held_solution(plant, 3, y0=y0)


def _solids_notes(evaluation):
    return [n for n in evaluation.notes if "suspended solids" in n]


@pytest.fixture(scope="module")
def asm1_with_inorganic(tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "asm1_iss.yaml"
    path.write_text(
        "model: {name: asm1_iss, extends: asm1}\n"
        "species:\n"
        "  - {name: XISS, units: g_TSS/m3, default_concentration: 0.0, phase: particulate,\n"
        "     description: inorganic solids, composition: {}}\n"
    )
    with pytest.warns(ModelFileWarning, match="XISS"):
        return load_model_from_file(path)


# ----- a feed without its solids state ---------------------------------------


def test_a_feed_without_its_solids_state_is_named_and_the_advice_clears_it(asm3):
    """The warning gives the state's value by hand (121.5), and setting the
    state to the formula it prints leaves nothing to warn of."""
    plant = _plant(asm3, asm3.influent(SOLIDS, Q=3000.0))
    (message,) = plant.check().warnings
    assert message.startswith("influent 'feed': XSS, the suspended solids of model 'asm3', is 0 ")
    assert "its particulates make 121.5," in message
    assert plant.check().ok  # advice, not an error
    assert f"  warning: {message}" in plant.check().summary().splitlines()

    formula = re.search(r"Set XSS to (.*?), plus", message).group(1)
    value = sum(
        float(weight) * SOLIDS[s] for weight, s in (term.split("*") for term in formula.split(" + "))
    )
    assert value == pytest.approx(121.5, rel=1e-12)
    assert _plant(asm3, asm3.influent({**SOLIDS, "XSS": value}, Q=3000.0)).check().warnings == []


def test_only_a_state_below_its_particulates_is_named(asm3):
    """More than the particulates is inorganic solids; 0.5 % less is rounding."""
    for value, named in ((211.5, 0), (120.9, 0), (119.0, 1)):
        plant = _plant(asm3, asm3.influent({**SOLIDS, "XSS": value}, Q=3000.0))
        assert len(plant.check().warnings) == named, value


def test_a_varying_feed_is_judged_on_its_flow_weighted_mean(asm3):
    """Two samples, 1 and 3 m³/d of 0 and 100 g/m³ XI: the flow is linear, the
    mean of Q*C is (0 + 300)/2 and of Q is 2, so XI is 75 and its TSS 56.25."""
    C = jnp.stack([asm3.concentrations({"XI": x}, base="zero") for x in (0.0, 100.0)])
    feed = InfluentSeries(t=jnp.array([0.0, 1.0]), Q=jnp.array([1.0, 3.0]), C=C, model=asm3)
    (message,) = _plant(asm3, feed).check().warnings
    assert "make 56.25," in message


def test_a_feed_written_as_expressions_is_checked(asm3):
    feed = InfluentExpression(asm3, Q=3000.0, composition={"XI": "40 + 20*sin(2*pi*t)"})
    (message,) = _plant(asm3, feed).check().warnings
    assert "make 30," in message  # 0.75 * 40


def test_a_feed_with_no_flow_or_no_particulates_is_not_named(asm3):
    assert _plant(asm3, asm3.influent(SOLIDS, Q=0.0)).check().warnings == []
    assert _plant(asm3, asm3.influent({"SS": 60.0}, Q=3000.0)).check().warnings == []


def test_a_record_at_one_instant_is_read_at_its_last_sample(asm3):
    """A step at t = 0 and nothing after it: the feed is the later sample."""
    C = jnp.stack([asm3.concentrations({"XI": x}, base="zero") for x in (0.0, 40.0)])
    feed = InfluentSeries(t=jnp.zeros(2), Q=jnp.full(2, 5.0), C=C, model=asm3)
    (message,) = _plant(asm3, feed).check().warnings
    assert "make 30," in message


def test_the_check_reads_a_concrete_feed_inside_a_trace_and_skips_a_traced_one(asm3):
    found = {}
    concrete = _plant(asm3, asm3.influent(SOLIDS, Q=3000.0))

    def traced(scale):
        found["concrete"] = concrete.check().warnings
        C = jnp.tile(asm3.concentrations(SOLIDS, base="zero") * scale, (2, 1))
        feed = InfluentSeries(t=np.arange(2.0), Q=np.ones(2), C=C, model=asm3)
        found["traced"] = _plant(asm3, feed).check().warnings
        reagent = Reagent(asm3, asm3.concentrations(SOLIDS, base="zero") * scale)
        clean = asm3.influent({"SS": 1.0}, Q=1.0)
        found["reagent"] = _plant(asm3, clean, reagent=reagent).check().warnings
        return scale

    jax.jit(traced)(1.0)
    assert len(found["concrete"]) == 1
    assert found["traced"] == [] and found["reagent"] == []


def test_a_state_whose_weights_are_not_determined_is_named_only_when_empty(tmp_path):
    """A particulate in no reaction leaves the TSS factors undetermined, so
    only an empty state can be told to be wrong, and no value is given."""
    path = tmp_path / "asm3_more.yaml"
    path.write_text(
        "model: {name: asm3_more, extends: asm3}\n"
        "species:\n"
        "  - {name: XNEW, units: g_COD/m3, default_concentration: 0.0, phase: particulate,\n"
        "     description: an organism without reactions, composition: {COD: 1.0}}\n"
    )
    model = load_model_from_file(path)
    (message,) = _plant(model, model.influent({"XNEW": 5.0}, Q=1.0)).check().warnings
    assert "but XNEW are not zero" in message and "Give XSS their TSS" in message
    given = model.influent({"XNEW": 5.0, "XSS": 1.0}, Q=1.0)
    assert _plant(model, given).check().warnings == []
    plant = _plant(model, given)
    settings = EvaluationSettings(roles={"effluent": "clarifier.overflow"})
    held = _held(plant, XNEW=5.0, XSS=100.0)
    assert _solids_notes(plant.evaluate(held, settings=settings)) == []


# ----- a reagent without it ---------------------------------------------------


def test_a_reagent_without_its_solids_state_is_named(asm2d):
    """Metal hydroxide is solids already, 1 g TSS/g, so the state is its value."""
    feed = asm2d.influent({"SF": 30.0}, Q=3000.0)
    bare = Reagent.from_species(asm2d, XMeOH=1e5, label="ferric")
    (message,) = _plant(asm2d, feed, reagent=bare).check().warnings
    assert message.startswith("unit 'dose', reagent 'ferric': XTSS, ")
    assert "Set XTSS to 1*XMeOH, plus" in message
    whole = Reagent.from_species(asm2d, XMeOH=1e5, XTSS=1e5)
    assert _plant(asm2d, feed, reagent=whole).check().warnings == []


def test_a_reagent_on_a_model_without_a_solids_state_has_none_to_name(asm1):
    dose = Reagent.from_species(asm1, XS=1e5)
    assert _plant(asm1, asm1.influent({"SS": 60.0}, Q=3000.0), reagent=dose).check().warnings == []


# ----- a particulate the TSS leaves out ---------------------------------------


def test_a_particulate_no_tss_counts_is_named_in_check_and_evaluate(asm1_with_inorganic):
    model = asm1_with_inorganic
    plant = _plant(model, model.influent({"XI": 30.0, "XISS": 45.0}, Q=3000.0))
    (message,) = plant.check().warnings
    assert "'asm1_iss' leave out XISS (g_TSS/m" in message and "XND" not in message
    evaluation = plant.evaluate(_held(plant, XI=1000.0, XISS=600.0))
    assert evaluation.sludge["MLSS"] == pytest.approx(750.0, rel=1e-12)  # XI alone
    (note,) = _solids_notes(evaluation)
    assert "leave out XISS" in note


def test_what_the_shipped_models_leave_out():
    """Nothing: ASM1's particulate nitrogen is part of solids it counts."""
    from aquakin.schema.loader import shipped_model_names

    found = {n: left_out(aquakin.load_model(n)) for n in shipped_model_names()}
    assert len(found) > 10 and set(found.values()) == {()}


@pytest.mark.parametrize(
    ("units", "expected"), [("g_N/m3", ()), ("g_TSS/m3", ("XND",)), ("g/m3", ("XND",))]
)
def test_a_content_of_other_solids_is_told_by_its_unit(tmp_path, units, expected):
    """By the unit and not the name, and only what loading the model warns of."""
    path = tmp_path / "m.yaml"
    path.write_text(
        "model: {name: m, version: '1'}\n"
        "species:\n"
        "  - {name: XS, units: g_COD/m3, default_concentration: 1.0, description: organics}\n"
        f"  - {{name: XND, units: '{units}', default_concentration: 1.0, description: n}}\n"
        "reactions:\n"
        "  - name: decay\n"
        "    rate: 'k * [XS]'\n"
        "    stoichiometry: {XS: -1}\n"
        "    parameters: {k: {value: 1.0, units: 1/d}}\n"
    )
    with pytest.warns(ModelFileWarning, match="XND") if units != "g_N/m3" else nullcontext():
        model = load_model_from_file(path)
    assert left_out(model) == expected


# ----- a negative concentration meets no limit --------------------------------


def test_a_negative_effluent_tss_meets_no_limit_and_both_readings_are_given(asm3):
    """The tank holds 1000 g/m³ of XI (750 of TSS) and a state of -800; the
    clarifier passes the same small share of both, so the effluent's two
    readings are in that ratio."""
    plant = _plant(asm3, asm3.influent(SOLIDS, Q=3000.0))
    evaluation = plant.evaluate(
        _held(plant, XI=1000.0, XSS=-800.0), settings=EvaluationSettings(limits=(TSS_LIMIT,))
    )
    (result,) = evaluation.compliance
    assert result.value < 0.0 and not result.passed and not evaluation.compliant
    (limit_note,) = [n for n in evaluation.notes if n.startswith("limit on effluent TSS")]
    assert "not counted as met" in limit_note and f"{result.value:.4g} g" in limit_note
    (note,) = _solids_notes(evaluation)
    held, counted = map(float, re.search(r"(\S+) and (\S+) g/m³ in the effluent", note).groups())
    assert held == pytest.approx(result.value, rel=1e-3)
    assert held / counted == pytest.approx(-800.0 / 750.0, rel=1e-3)
    assert "-800 and 750 g/m³ in unit 'tank'" in note


def test_a_complete_feed_leaves_the_starting_state_as_the_cause(asm3):
    """The feed holds its solids, so check() has nothing to name; the tank was
    started 10 % below them (675 of 750), and the note gives that cause."""
    plant = _plant(asm3, asm3.influent({**SOLIDS, "XSS": 121.5}, Q=3000.0))
    (note,) = _solids_notes(plant.evaluate(_held(plant, XI=1000.0, XSS=675.0)))
    assert plant.check().warnings == [] and "675 and 750 g/m³ in unit 'tank'" in note
    assert "or the run started with too little of it" in note


def test_each_place_is_read_only_where_it_is_known(asm3):
    """From the streams alone, only the effluent; without an effluent, only the
    tank."""
    plant = _plant(asm3, asm3.influent(SOLIDS, Q=3000.0))
    held = _held(plant, XI=1000.0, XSS=-800.0)
    streams = {"effluent": plant.stream(held, "effluent")}
    (note,) = _solids_notes(evaluate_streams(plant, held.t, streams))
    assert "in the effluent" in note and "in unit 'tank'" not in note
    settings = EvaluationSettings(roles={"wastage": "split.waste"})
    (note,) = _solids_notes(plant.evaluate(held, settings=settings))
    assert "in unit 'tank'" in note and "in the effluent" not in note


def test_agreeing_readings_are_not_noted(asm3):
    plant = _plant(asm3, asm3.influent({**SOLIDS, "XSS": 121.5}, Q=3000.0))
    settings = EvaluationSettings(limits=(TSS_LIMIT,))
    evaluation = plant.evaluate(_held(plant, XI=1000.0, XSS=750.0), settings=settings)
    assert _solids_notes(evaluation) == [] and evaluation.compliant


ASM3_SOLIDS = ["XI", "XS", "XH", "XSTO", "XA", "XSS"]
#: Where a case's settings, or their defaults, name ASM1 species: ASM3's.
ASM3_NAMES = {
    "activated_sludge_tank": {
        "zones": [{"name": "anox", "volume": 1000.0}, {"name": "aer", "volume": 2000.0}],
    },
    "clarifier": {"particulate_species": ASM3_SOLIDS},
    "ideal_clarifier": {"particulate_species": ASM3_SOLIDS},
    "primary_clarifier": {"settling_species": ASM3_SOLIDS},
    "thickener": {"settling_species": ASM3_SOLIDS, "tss_species": ASM3_SOLIDS[:-1]},
    "pi_controller": {"measured_species": "SO2"},
    "sensor": {"measured": "SNOX"},
    "expression_controller": {"law": "clip(offset + Kp*([SNH4] - sp), 0, 240)"},
    "dosing": {"reagent": {"model": "asm3", "label": "carbon", "composition": {"SS": 4e5}}},
}
#: The catalogue kinds an activated-sludge plant can hold (evaluate refuses the
#: digesters here, which an influent feeds), and those that are reactors.
SLUDGE_KINDS = [k for k in catalogue_kinds() if CASES[k].get("model", "asm1") == "asm1"]
REACTORS = {"activated_sludge_tank", "cstr", "ifas", "mbr", "sbr"}


@pytest.mark.parametrize("kind", SLUDGE_KINDS)
def test_every_unit_kind_is_evaluated_and_a_reactor_is_read_by_its_liquid(kind):
    """A unit's state may hold more than its liquid (a membrane's fouling, a
    biofilm, a volume and a settler). Every liquid here holds 1000 g/m³ of XI
    (750 of TSS) and a solids state of -800, so a reactor's note says those."""
    settings = {**CASES[kind], **ASM3_NAMES.get(kind, {})}
    if "model" in settings:
        settings["model"] = "asm3"
    plant = one_unit_plant(kind, settings=settings).plant
    plant.check()
    liquid = {"XI": 1000.0, "XSS": -800.0}
    overrides = {}
    for name in plant.units:
        if name in plant.activated_sludge_reactors(require_volume=False):
            model = plant.units[name].model
            state = plant.units[name].initial_state()
            C = model.concentrations(liquid, base="zero")
            overrides[name] = state.at[: model.n_species].set(C)
    solution = held_solution(plant, 3, y0=plant.initial_state(overrides=overrides))
    notes = _solids_notes(plant.evaluate(solution))
    assert (kind in REACTORS) == any(n[0] == "u" for n in overrides)
    if overrides:
        (note,) = notes
        assert re.search(r"-800 and 750 g/m³ in unit '(u|buffer|sink_)", note), note


@pytest.mark.parametrize("kind", SLUDGE_KINDS)
def test_every_unit_kind_without_a_solids_state_is_evaluated_with_no_solids_note(kind):
    """ASM1 has one reading of its solids, so there is nothing to compare."""
    plant = one_unit_plant(kind).plant
    plant.check()
    evaluation = plant.evaluate(held_solution(plant, 3))
    assert evaluation.window == (0.0, 1.0) and _solids_notes(evaluation) == []


T = np.linspace(0.0, 2.0, 5)


@pytest.mark.parametrize(
    ("limit", "level", "passed"),
    [
        (Limit("effluent", "TSS", 20.0), -3.0, False),
        (Limit("effluent", "TSS", 20.0, basis="load"), -3.0, False),
        (Limit("effluent", "TSS", 20.0, basis="time_above"), -3.0, False),
        (Limit("effluent", "TSS", 20.0, basis="percentile", q=95), -3.0, False),
        (Limit("effluent", "TSS", 20.0, period=1.0), -3.0, False),
        (Limit("effluent", "TSS", 20.0), -0.01, True),  # a solve's round-off
        (Limit("effluent", "TSS", 20.0), 3.0, True),
        (Limit("effluent", "T", 20.0), -3.0, True),  # °C
        (Limit("effluent", "gap = SNO - SNH", 20.0), -3.0, True),  # a difference
    ],
)
def test_a_limit_is_met_only_by_a_concentration_that_can_exist(limit, level, passed):
    result = check_limit(T, np.ones(5), np.full(5, level), limit)
    assert result.passed is passed


def test_the_limit_chart_says_the_concentration_is_negative():
    chart = limit_chart(T, np.ones(5), np.full(5, -3.0), "g/m³", 1.0, TSS_LIMIT)
    assert chart.description.endswith("not counted as met: the concentration is negative")


# ----- the flowsheet check passes them on ------------------------------------


def test_check_spec_passes_the_warnings_on(asm3):
    plant = _plant(asm3, asm3.influent(SOLIDS, Q=3000.0))
    assert check_spec(plant.to_spec())["warnings"] == plant.check().warnings != []
