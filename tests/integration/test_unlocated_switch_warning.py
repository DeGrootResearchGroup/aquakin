"""A plant or reactor says when an expression switches where a solve cannot find.

A solve ends a step on every switch of the clock it knows. One it does not know
(``step(sin(t))``) is told in one warning when the plant is put together, or the
reactor's inlet is given, with a form whose switches are found.
"""

import ast
import re
import warnings
from pathlib import Path

import pytest
import yaml

import aquakin
from aquakin.core.time_expr import CONSTANTS, FUNCTIONS, compile_time_expression
from aquakin.plant import CSTRUnit, ExpressionController, Plant, SetpointSplitter
from aquakin.plant.bsm import build_bsm1, build_bsm2
from aquakin.plant.influent import InfluentExpression
from aquakin.plant.unlocated_switches import unlocated_switches

ROOT = Path(__file__).parents[2]
FOUND = "step(0.1 - mod(t, 1))"
SAID = "cannot find the times at which some expressions switch"


def _plant(model, *, Q=FOUND, T=290.0, A=FOUND, dose=FOUND, law=FOUND):
    """A split feed to one aerated tank, with an expression in every place that
    takes one: the feed's flow, temperature and concentration, a pumped flow and a
    control law."""
    plant = Plant("pulsed", time_unit="s")
    plant.add_unit(
        SetpointSplitter(name="split", model=model, output_port_flows={"dose": dose},
                         remainder_port="rest")
    )
    plant.add_unit(
        CSTRUnit(name="tank", model=model, volume=100.0, input_port_names=["inlet"],
                 conditions={"T": 293.15})
    )
    plant.connect("split.dose", "tank.inlet")
    plant.add_influent(
        "feed",
        InfluentExpression(model, Q=Q, T=T, composition={"A": A}, time_unit="s"),
        to="split",
    )
    plant.add_unit(ExpressionController("pulse", model=model, signal_name="s", law=law))
    plant.connect("tank.out", "pulse.measured")
    return plant


def _said(record):
    return [str(w.message) for w in record if SAID in str(w.message)]


def test_one_warning_names_every_expression_and_a_form_that_is_found(simple_model):
    """In every place of a plant that takes an expression; told once, not again by
    the solves that follow, and listed by ``check``."""
    hidden = {
        "Q": "30 + step(sin(t))",
        "T": "290 + step(sin(2*t))",
        "A": "1 + step(sin(3*t))",
        "dose": "10 + step(sin(4*t))",
        "law": "step([A] - 3) + step(sin(5*t))",
    }
    plant = _plant(simple_model, **hidden)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        plant.initial_state()
        plant.solve((0.0, 1.0))
    (text,) = _said(record)
    for name, key in (("influent 'feed'", "QTA"), ("unit 'split'", ["dose"]), ("unit 'pulse'", ["law"])):
        for k in key:
            assert f"{name}: {hidden[k]!r}" in text
    for form in re.findall(r" as (step\([^:]*?)(?:, [a-z]|\. )", text):
        assert compile_time_expression(form).unlocated_switches == 0, form
    assert [t for t in plant.check().warnings if SAID in t] == [text.split(": ", 1)[1]]


def test_the_switches_that_are_found_and_those_of_the_state_say_nothing(simple_model):
    """A control law's ``step`` of a species switches where the solution puts it,
    which is no switch of the clock."""
    plant = _plant(simple_model, law="step([A] - 3) + step(sin([A]))*step(t - 2)")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        plant.initial_state()
    assert _said(record) == [] and unlocated_switches(plant) == []


def test_a_reactors_inlet_says_so_when_it_is_given(simple_model):
    def reactor(inlet):
        return aquakin.DispersedFlowReactor(
            simple_model, aquakin.SpatialConditions.uniform(1, T=293.15),
            aquakin.AxialGeometry(1.0, 4), 0.1, dispersion=0.0, inlet=inlet
        )

    with pytest.warns(UserWarning, match=re.escape("A: 'step(1 - abs(t - 3))'")):
        built = reactor({"A": "step(1 - abs(t - 3))"})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet = reactor({"A": FOUND, "B": 1.0})
    assert built.model is quiet.model


def _written_in(path):
    """The expressions with a jump in a file: its strings, or its YAML's."""
    if path.suffix == ".py":
        nodes = ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        texts = [n.value for n in nodes if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    else:
        texts, todo = [], [yaml.safe_load(path.read_text(encoding="utf-8"))]
        while todo:
            item = todo.pop()
            if isinstance(item, dict):
                todo += item.values()
            elif isinstance(item, list):
                todo += item
            elif isinstance(item, str):
                texts.append(item)
    return [s for s in texts if re.search(r"\b(step|floor|mod)\(", s) and "\n" not in s]


def test_no_shipped_example_or_project_has_an_expression_that_warns():
    files = [*ROOT.glob("examples/**/*.py"), *ROOT.glob("examples/**/*.yaml")]
    files += [*ROOT.glob("aquakin/projects/**/*.yaml"), *ROOT.glob("aquakin/plant/bsm/*.py")]
    written = [(path.name, s) for path in files for s in _written_in(path)]
    assert any(name == "pna_intermittent_aeration.py" for name, _ in written)
    for name, text in written:
        named = set(re.findall(r"[A-Za-z_]\w*", text)) - {"t", *FUNCTIONS, *CONSTANTS}
        f = compile_time_expression(text, constants=dict.fromkeys(named, 0.3))
        assert f.unlocated_switches == 0, (name, text)


@pytest.mark.parametrize("build", [build_bsm1, build_bsm2])
def test_the_benchmark_plants_do_not_warn(build):
    plant = build()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        plant.initial_state()
    assert _said(record) == [] and unlocated_switches(plant) == []


def test_the_check_of_the_coloured_jacobian_looks_inside_a_repeating_pulse(simple_model):
    """The pattern is compared with the dense Jacobian where the inputs are the ones
    that come later: here inside a pulse of 0.2 of every 2, and between two."""
    from aquakin.plant.colored import _times_inputs_change

    plant = _plant(simple_model, Q="30 + step(0.2 - mod(t - 1, 2))", A=1.0, dose=10.0, law="1")
    plant.initial_state()
    for start in (0.0, 7.5):
        inside = _times_inputs_change(plant, plant.default_parameters(), start)
        on = [(t - 1.0) % 2.0 < 0.2 for t in inside]
        assert any(on) and not all(on) and min(inside) > start
