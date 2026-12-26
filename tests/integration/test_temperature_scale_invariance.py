"""A model gives the same answer with its temperature in kelvin or in Celsius, and
a temperature on the wrong scale is refused where it enters (#1611, step 1).

**Invariance.** :func:`~tests.model_variants.with_temperature_on_other_scale`
writes a model with its ``T`` condition declared on the other scale, reading it
back where the model reads it (``{T}`` in an expression, each ``ref_T``, the
blocks that convert a temperature themselves). The same temperature, written
on each model's own scale, must give the same numbers: from every shipped
model's reaction term, from every reactor the library exports, and from a plant,
whichever route the temperature takes into it (a unit's static condition, an
inflow temperature in kelvin or declared in degC, ``Plant.set_temperature``,
the ``"<unit>.T"`` parameter).

**Refusal.** A temperature on the wrong scale (15 for a kelvin model, 288.15 for
a Celsius one) runs every corrected rate at ``theta ** 273`` and gives finite,
wrong numbers, so each entry point refuses it, and the value its message
advises is accepted. That holds on every route: a reactor's construction, its
``conditions`` assigned later or given to one solve, a particle track, a CFD
step, a unit's static condition, ``set_temperature``, an influent's ``T`` (a
number or an expression of time) and the ``"<unit>.T"`` plant parameter.
"""

import inspect
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
import yaml

import aquakin
import aquakin.integrate
from aquakin import SpatialConditions
from aquakin.core.temperature import ZERO_CELSIUS
from aquakin.plant import CSTRUnit, HeadspaceDigesterUnit, Plant
from aquakin.plant.biogas import digester_temperature_C
from aquakin.plant.catalog import build_unit, unit_kinds
from aquakin.plant.influent import InfluentExpression, InfluentSeries
from aquakin.schema.loader import (
    load_model,
    parse_model_yaml,
    shipped_model_data,
    shipped_model_names,
)
from aquakin.utils.unit_convert import temperature_scale
from tests import unit_cases
from tests.catalog_cases import BUILDABLE
from tests.conftest import EXAMPLES
from tests.helpers import held_solution
from tests.model_variants import compiled, temperature_scale_of, with_temperature_on_other_scale
from tests.unit_systems import CELSIUS as CELSIUS_SYSTEM
from tests.unit_systems import CELSIUS_COD

FIXTURES = Path(__file__).parents[1] / "fixtures"
PLANTWIDE_CORE = EXAMPLES / "plantwide" / "models" / "plantwide_core.yaml"

#: Two temperatures away from every reference temperature a shipped model uses
#: (20 and 35 °C), so a correction read on the wrong scale cannot cancel.
CELSIUS = (12.0, 30.0)

# A decay whose rate reads the temperature three ways: a theta correction of its
# rate constant, an Arrhenius factor, and the condition in an expression.
_KELVIN_MODEL = """\
model: {name: scale_decay}
species:
  - {name: A, units: g/m3, default_concentration: 1.0, phase: soluble}
  - {name: B, units: g/m3, default_concentration: 0.0, phase: soluble}
conditions:
  - {name: T, units: K, default: 293.15}
parameters:
  k: {value: 0.5, units: 1/d, temperature: {theta: 1.07, ref_T: 293.15}}
  kA: {value: 1.0e6, units: 1/d}
  kT: {value: 0.02, units: 1/d}
reactions:
  - name: corrected
    rate: "k * [A]"
    stoichiometry: {A: -1, B: 1}
  - name: activated
    rate: "arrhenius(kA, 40000) * [A]"
    stoichiometry: {A: -1, B: 1}
  - name: proportional
    rate: "kT * ({T} - 273.15) / 20 * [A]"
    stoichiometry: {A: -1, B: 1}
"""


@pytest.fixture(scope="module")
def scale_pair():
    """The decay model in kelvin and the same model in Celsius."""
    data = parse_model_yaml(_KELVIN_MODEL)
    celsius, _ = with_temperature_on_other_scale(data)
    return compiled(data), compiled(celsius)


def _on_scale(model, celsius: float) -> float:
    """``celsius`` written on ``model``'s own temperature scale."""
    kelvin = temperature_scale(model.condition_units["T"]) == "kelvin"
    return celsius + ZERO_CELSIUS if kelvin else celsius


def _on_other_scale(model, celsius: float) -> float:
    """``celsius`` written on the scale ``model`` does *not* declare."""
    kelvin = temperature_scale(model.condition_units["T"]) == "kelvin"
    return celsius if kelvin else celsius + ZERO_CELSIUS


# ----- every shipped model -------------------------------------------------------

_TEMPERATURE_MODELS = [n for n in shipped_model_names() if temperature_scale_of(shipped_model_data(n))]


def test_shipped_models_with_a_temperature_are_checked():
    """The models below are those that declare ``T`` on a temperature scale;
    a model that reads none (UV / ozone kinetics) has nothing to compare."""
    assert len(_TEMPERATURE_MODELS) >= 15
    for name in set(shipped_model_names()) - set(_TEMPERATURE_MODELS):
        assert "T" not in load_model(name).conditions_required


@pytest.mark.parametrize("name", _TEMPERATURE_MODELS)
def test_a_shipped_model_gives_the_same_reaction_term_on_either_temperature_scale(name):
    """``dCdt`` at the default state is the same at 12 °C and 30 °C written on
    each model's own scale, and it moves between the two temperatures (so the
    comparison is not between two terms that ignore ``T``)."""
    original = load_model(name)
    other = compiled(with_temperature_on_other_scale(shipped_model_data(name))[0])
    C, p = original.default_concentrations(), original.default_parameters()

    def term(model, celsius):
        conditions = {k: jnp.asarray([v]) for k, v in original.condition_defaults().items()}
        conditions["T"] = jnp.asarray([_on_scale(model, celsius)])
        return np.asarray(model.dCdt(C, p, conditions, 0))

    cold, warm = (term(original, c) for c in CELSIUS)
    # Some entry moves by far more than the comparison's tolerance below.
    assert np.max(np.abs(warm - cold)) > 1e-8 * np.max(np.abs(cold)), f"{name}: T moves nothing"
    for celsius, expected in zip(CELSIUS, (cold, warm), strict=True):
        # The same arithmetic on the same temperature: equal up to the rounding
        # of one 273.15 offset.
        np.testing.assert_allclose(term(other, celsius), expected, rtol=1e-12, atol=0)


# ----- every reactor -------------------------------------------------------------

_C0 = jnp.asarray([1.0, 0.0])
_T_EVAL = jnp.linspace(0.0, 1.0, 5)


def _uniform(model, celsius):
    return SpatialConditions.uniform(T=_on_scale(model, celsius))


def _run_batch(model, celsius):
    return aquakin.BatchReactor(model, _uniform(model, celsius)).solve(_C0, (0.0, 1.0), _T_EVAL).C


def _run_plug_flow(model, celsius):
    return aquakin.PlugFlowReactor(model, _uniform(model, celsius), 5, 1.0, 1.0).solve(_C0).C


def _run_dispersed_flow(model, celsius):
    reactor = aquakin.DispersedFlowReactor(
        model, _uniform(model, celsius), aquakin.AxialGeometry(1.0, 8), 1.0,
        dispersion_number=0.1, inlet=_C0,
    )
    return reactor.solve(jnp.zeros(2), (0.0, 1.0), _T_EVAL).C


def _run_tanks_in_series(model, celsius):
    reactor = aquakin.TanksInSeries(model, _uniform(model, celsius), 3, 1.0, inlet=_C0)
    return reactor.solve(jnp.zeros(2), (0.0, 1.0), _T_EVAL).C


def _run_biofilm(model, celsius):
    reactor = aquakin.BiofilmReactor(
        model, _uniform(model, celsius), n_layers=4, thickness=1e-3,
        area_per_volume=100.0, diffusivity=1e-3, boundary_layer=1e-4,
    )
    return reactor.solve(jnp.tile(_C0, (5, 1)), (0.0, 1.0), _T_EVAL).C


def _run_particle_track(model, celsius):
    T = _on_scale(model, celsius)
    track = aquakin.Track(t=jnp.asarray([0.0, 1.0]), fields={"T": jnp.asarray([T, T])})
    return aquakin.ParticleTrackReactor(model, track, n_save=5).solve(_C0).C


def _run_cfd(model, celsius):
    C = np.tile(np.asarray(_C0), (3, 1))
    return aquakin.CFDReactor(model).step(C, {"T": np.full(3, _on_scale(model, celsius))}, dt=1.0)


#: How each reactor the library exports is run for a day from A = 1 (or fed
#: A = 1). A reactor class added to ``aquakin.integrate`` fails
#: ``test_every_exported_reactor_is_run_on_both_scales`` until it has a row.
RUNS = {
    "BatchReactor": _run_batch,
    "PlugFlowReactor": _run_plug_flow,
    "DispersedFlowReactor": _run_dispersed_flow,
    "TanksInSeries": _run_tanks_in_series,
    "BiofilmReactor": _run_biofilm,
    "ParticleTrackReactor": _run_particle_track,
    "CFDReactor": _run_cfd,
}


def _exported_reactors() -> set[str]:
    """The classes ``aquakin.integrate`` exports that run a model: constructed
    on a ``model``, with a ``solve`` or a ``step``."""
    found = set()
    for name in aquakin.integrate.__all__:
        obj = getattr(aquakin.integrate, name)
        if not inspect.isclass(obj) or not (hasattr(obj, "solve") or hasattr(obj, "step")):
            continue
        params = list(inspect.signature(obj.__init__).parameters)
        if params[1:2] == ["model"]:
            found.add(name)
    return found


def test_every_exported_reactor_is_run_on_both_scales():
    assert _exported_reactors() == set(RUNS)


@pytest.mark.parametrize("reactor", sorted(RUNS))
def test_a_reactor_gives_the_same_answer_on_either_temperature_scale(scale_pair, reactor):
    """The kelvin and the Celsius model, each given 12 °C on its own scale,
    give the same concentrations; 30 °C gives other ones."""
    kelvin, celsius = scale_pair
    run = RUNS[reactor]
    expected = np.asarray(run(kelvin, CELSIUS[0]))
    warm = np.asarray(run(kelvin, CELSIUS[1]))
    assert np.max(np.abs(warm - expected)) > 1e-3, f"{reactor}: T moves nothing"
    # Two adaptive solves of the same right-hand side, equal up to the offset's
    # rounding: the step sequences agree, so far below the solver's rtol.
    np.testing.assert_allclose(np.asarray(run(celsius, CELSIUS[0])), expected, rtol=1e-9, atol=1e-12)


# ----- a plant -------------------------------------------------------------------


def _tank(model, *, static_celsius=15.0, feed_T=None, feed_units=None):
    """One CSTR (V = 100 m3) of ``model`` fed 10 m3/d of A = 1, its static
    temperature written on the model's scale, its feed's ``T`` as given."""
    plant = Plant("scale_tank", time_unit="d")
    plant.add_unit(
        CSTRUnit("tank", model, volume=100.0, input_port_names=["inlet"],
                 conditions={"T": _on_scale(model, static_celsius)})
    )
    feed = InfluentSeries.constant(model, Q=10.0, T=feed_T, units=feed_units, A=1.0, B=0.0)
    plant.add_influent("feed", feed, to="tank.inlet")
    return plant


_STATE = jnp.asarray([0.6, 0.4])


def _derivative(plant, params=None):
    return np.asarray(plant.derivative(_STATE, params))


def test_a_plant_gives_the_same_solve_on_either_temperature_scale(scale_pair):
    """A day's solve of the tank at a static 12 °C is the same for the kelvin
    and the Celsius model, and differs from one at 30 °C."""
    kelvin, celsius = scale_pair
    runs = {}
    for name, model, at in (("K", kelvin, 12.0), ("C", celsius, 12.0), ("K30", kelvin, 30.0)):
        plant = _tank(model, static_celsius=at)
        runs[name] = np.asarray(plant.solve(t_span=(0.0, 1.0), t_eval=_T_EVAL).state)
    assert np.max(np.abs(runs["K30"] - runs["K"])) > 1e-3
    np.testing.assert_allclose(runs["C"], runs["K"], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    "route",
    ["static condition", "inflow T in kelvin", "inflow T in degC", "set_temperature", "unit T parameter"],
)
def test_every_route_of_a_plant_temperature_gives_the_same_derivative(scale_pair, route):
    """Whichever way 12 °C reaches the tank, the kelvin and the Celsius model
    give the plant the same derivative, and 30 °C by that route another."""

    def derivative(model, celsius):
        if route == "static condition":
            return _derivative(_tank(model, static_celsius=celsius))
        if route == "inflow T in kelvin":
            return _derivative(_tank(model, feed_T=celsius + ZERO_CELSIUS))
        if route == "inflow T in degC":
            return _derivative(_tank(model, feed_T=celsius, feed_units={"T": "degC"}))
        plant = _tank(model)
        if route == "set_temperature":
            plant.set_temperature(celsius)
            return _derivative(plant)
        # The "<unit>.T" parameter is in kelvin whatever the model's scale.
        params = plant.parameter_values()
        return _derivative(plant, params.at[plant.parameter_index("tank.T")].set(celsius + ZERO_CELSIUS))

    kelvin, celsius = scale_pair
    expected = derivative(kelvin, CELSIUS[0])
    assert np.max(np.abs(derivative(kelvin, CELSIUS[1]) - expected)) > 1e-3
    # One RHS evaluation of the same arithmetic: equal up to the offset's rounding.
    np.testing.assert_allclose(derivative(celsius, CELSIUS[0]), expected, rtol=1e-12, atol=1e-15)


# ----- what surrounds a solve (#1985, step 1) ------------------------------------

#: Agreement of a case on the two scales, relative to each figure's largest value:
#: two decades above the ``rtol`` of ``1e-9`` its solves are given.
CASE_RTOL = 1e-7


def _celsius_systems(case):
    if not case.celsius:
        return []
    return [CELSIUS_SYSTEM, *([CELSIUS_COD] if CELSIUS_COD.name in case.fast else [])]


@pytest.mark.parametrize("pairs", unit_cases.grouped(_celsius_systems))
def test_a_calculation_gives_the_same_answer_on_either_temperature_scale(pairs):
    """Every public calculation, on the cases of :mod:`tests.unit_cases` with their
    models in degrees Celsius. The fast tier's also have the COD amounts in smaller
    units, so that one run of a family sees a fault of either."""
    assert unit_cases.disagreements(pairs, CASE_RTOL) == []


def _celsius(data):
    return compiled(with_temperature_on_other_scale(data)[0])


def test_stripped_n2o_is_the_same_on_either_scale():
    """The N2O stripped at a kLa corrected to 30 °C, off the correction's 20 °C."""
    data = yaml.safe_load((FIXTURES / "stripped_gas_model.yaml").read_text(encoding="utf-8"))
    data.setdefault("conditions", [{"name": "T", "units": "K", "default": 293.15}])

    def emission(model, at=30.0, corrected=True):
        plant = Plant("strip", time_unit="d")
        aeration = aquakin.Aeration(kla=120.0, stripped={"SN2O": 0.9}, temperature_correction=corrected)
        plant.add_unit(CSTRUnit("tank", model, 1000.0, ["in"], aeration=aeration,
                                conditions={"T": _on_scale(model, at)}))
        plant.add_influent("feed", model.influent({"SS": 200.0, "SN2O": 2.0}, Q=2000.0), to="tank.in")
        return aquakin.direct_n2o_emission(plant, held_solution(plant, 3, y0=1.0 + plant.initial_state()))

    kelvin = emission(compiled(data))
    assert abs(emission(compiled(data), corrected=False) / kelvin - 1.0) > 0.05
    assert emission(_celsius(data)) == pytest.approx(kelvin, rel=1e-12)


def test_a_digester_gives_the_same_gas_and_heating_on_either_scale():
    """The biogas and the heating of the plant-wide core's digester at 35 °C, whose
    gases leave by their Henry constants there, and of its rate of change."""
    data = yaml.safe_load(PLANTWIDE_CORE.read_text(encoding="utf-8"))

    def answers(model, at=35.0):
        plant = Plant("digester", time_unit="d")
        plant.add_unit(HeadspaceDigesterUnit("digester", model, volume=2000.0, gas_volume=200.0,
                                             conditions={"T": _on_scale(model, at), "pH": 7.1}))
        plant.add_influent("sludge", model.influent({}, Q=100.0, T=288.15), to="digester.inlet")
        # Off zero, with enough gas in the headspace's five states to vent.
        y0 = (jnp.abs(plant.initial_state()) + 1.0).at[-5:].set(500.0)
        sol = held_solution(plant, 3, y0=y0)
        params = plant.default_parameters()
        heating = aquakin.heating_energy(sol.t, np.full(3, 100.0), 15.0, digester_temperature_C(plant, params))
        gas = plant.digester_gas(sol)
        return {"derivative": np.asarray(plant.derivative(y0)), "gas": np.asarray(gas.Q), "heating": heating}

    kelvin, celsius = answers(compiled(data)), answers(_celsius(data))
    assert kelvin["gas"][0] > 0.0
    assert np.max(np.abs(answers(compiled(data), at=45.0)["derivative"] - kelvin["derivative"])) > 1e-3
    assert unit_cases.differences(kelvin, celsius, 1e-9) == []


def test_a_stream_exported_and_read_back_keeps_its_temperature(scale_pair, tmp_path):
    """A tank's outflow at 12 °C, written as CSV and fed to a plant of the other
    model, reaches it at 12 °C (a stream carries kelvin on either scale)."""
    for number, (model, other) in enumerate((scale_pair, scale_pair[::-1])):
        plant = _tank(model, feed_T=12.0, feed_units={"T": "degC"})
        file = tmp_path / f"out{number}.csv"
        plant.stream(plant.solve((0.0, 1.0), t_eval=_T_EVAL), "tank.out").to_csv(file)
        feed = aquakin.read_influent_csv(file, other)
        np.testing.assert_allclose(np.asarray(feed.T), 285.15, rtol=1e-12)


# ----- refusal of a temperature on the wrong scale -------------------------------

#: The reactors built from ``conditions``, and how each solves once at
#: ``conditions`` given to that solve.
_CONSTRUCTED = {
    "BatchReactor": lambda m, c: aquakin.BatchReactor(m, c),
    "PlugFlowReactor": lambda m, c: aquakin.PlugFlowReactor(m, c, 5, 1.0, 1.0),
    "DispersedFlowReactor": lambda m, c: aquakin.DispersedFlowReactor(
        m, c, aquakin.AxialGeometry(1.0, 8), 1.0, dispersion_number=0.1
    ),
    "TanksInSeries": lambda m, c: aquakin.TanksInSeries(m, c, 3, 1.0),
    "BiofilmReactor": lambda m, c: aquakin.BiofilmReactor(
        m, c, n_layers=4, thickness=1e-3, area_per_volume=100.0, diffusivity=1e-3,
        boundary_layer=1e-4,
    ),
}

_SOLVE_AT = {
    "BatchReactor": lambda r, c: r.solve(jnp.array([1.0, 0.0]), (0.0, 1.0), conditions=c),
    "PlugFlowReactor": lambda r, c: r.solve(jnp.array([1.0, 0.0]), conditions=c),
    "DispersedFlowReactor": lambda r, c: r.solve(jnp.zeros(2), (0.0, 1.0), conditions=c),
    "TanksInSeries": lambda r, c: r.solve(jnp.zeros(2), (0.0, 1.0), conditions=c),
    "BiofilmReactor": lambda r, c: r.solve(jnp.array([1.0, 0.0]), (0.0, 1.0), conditions=c),
}


def _advice(model) -> str:
    """The message fragment of a refusal of 15 °C written on the wrong scale."""
    if temperature_scale(model.condition_units["T"]) == "kelvin":
        return r"is in kelvin, but 15\.0 reads as Celsius; pass 288\.15 for 15 °C"
    return r"is in Celsius, but 288\.15 reads as kelvin; pass 15(\.0)? for 288\.15 K"


@pytest.mark.parametrize("scale", ["kelvin", "celsius"])
@pytest.mark.parametrize("reactor", sorted(_CONSTRUCTED))
def test_a_reactor_refuses_a_temperature_on_the_wrong_scale(scale_pair, reactor, scale):
    """Building a reactor with 15 °C written on the scale its model does not
    declare is refused, naming the value to pass; that value builds."""
    model = scale_pair[0 if scale == "kelvin" else 1]
    build = _CONSTRUCTED[reactor]
    with pytest.raises(ValueError, match=rf"{reactor}: condition 'T' .*{_advice(model)}"):
        build(model, SpatialConditions.uniform(T=_on_other_scale(model, 15.0)))
    built = build(model, SpatialConditions.uniform(T=_on_scale(model, 15.0)))
    assert float(built.conditions.fields["T"][0]) == pytest.approx(_on_scale(model, 15.0), rel=1e-15)


_CONDITIONED_KINDS = sorted(
    kind for kind, k in unit_kinds().items() if any(s.type == "conditions" for s in k.settings)
)


def test_the_catalogue_kinds_with_conditions_are_checked():
    """Every kind with a ``conditions`` setting has settings that build it."""
    assert _CONDITIONED_KINDS
    assert set(_CONDITIONED_KINDS) <= set(BUILDABLE)


@pytest.mark.parametrize("kind", _CONDITIONED_KINDS)
def test_every_catalogue_unit_refuses_a_temperature_on_the_wrong_scale(catalogue_models, kind):
    """Each unit kind whose settings carry conditions refuses its model's ``T``
    written on the other scale by the time it is in a plant (a unit group's
    members are built when it is added), naming the value to pass."""
    settings = BUILDABLE[kind]
    for s in unit_kinds()[kind].settings:
        if s.type != "conditions":
            continue
        given = {**(settings.get(s.name) or {}), "T": 15.0}
        plant = Plant("refusal", time_unit="d")
        with pytest.raises(ValueError, match=r"condition 'T' \(declared 'K'\) is in kelvin, but 15\.0 reads as Celsius"):
            plant.add_unit(build_unit(kind, "u", {**settings, s.name: given}, models=catalogue_models))
        plant.add_unit(
            build_unit(kind, "u", {**settings, s.name: {**given, "T": 288.15}}, models=catalogue_models)
        )
        assert "u" in plant.units or any(n.startswith("u_") for n in plant.units)


@pytest.mark.parametrize("scale", ["kelvin", "celsius"])
def test_a_plant_unit_refuses_a_static_temperature_on_the_wrong_scale(scale_pair, scale):
    """A CSTR's ``conditions`` are on its model's scale, kelvin or Celsius."""
    model = scale_pair[0 if scale == "kelvin" else 1]
    with pytest.raises(ValueError, match=rf"CSTRUnit 'tank': condition 'T' .*{_advice(model)}"):
        CSTRUnit("tank", model, volume=1.0, input_port_names=["in"], conditions={"T": _on_other_scale(model, 15.0)})
    unit = CSTRUnit("tank", model, volume=1.0, input_port_names=["in"], conditions={"T": _on_scale(model, 15.0)})
    assert unit.static_temperature_K() == pytest.approx(288.15, rel=1e-15)


@pytest.mark.parametrize("scale", ["kelvin", "celsius"])
def test_set_temperature_refuses_a_temperature_on_the_wrong_scale(scale_pair, scale):
    """``Plant.set_temperature`` takes °C and a unit's ``set_temperature`` kelvin,
    whatever the model's scale; the advised value sets 15 °C."""
    model = scale_pair[0 if scale == "kelvin" else 1]
    plant = _tank(model)
    with pytest.raises(ValueError, match=r"Plant\.set_temperature's T is in Celsius, but 288\.15 reads as kelvin; pass 15"):
        plant.set_temperature(288.15)
    with pytest.raises(ValueError, match=r"set_temperature's temperature is in kelvin, but 15\.0 reads as Celsius"):
        plant.units["tank"].set_temperature(15.0)
    plant.set_temperature(15.0)
    assert plant.units["tank"].static_temperature_K() == pytest.approx(288.15, rel=1e-15)


@pytest.mark.parametrize("scale", ["kelvin", "celsius"])
def test_an_influent_refuses_a_temperature_on_the_wrong_scale(scale_pair, scale):
    """An influent's ``T`` is kelvin unless its ``units`` declare degC, for a
    sampled series and a numeric expression feed alike; the advised value is
    held as 288.15 K."""
    model = scale_pair[0 if scale == "kelvin" else 1]
    without_units = r"T, without units=\{'T': 'degC'\}, is in kelvin, but 15\.0 reads as Celsius; pass 288\.15"
    with pytest.raises(ValueError, match=without_units):
        InfluentSeries.constant(model, Q=1.0, T=15.0, A=1.0)
    with pytest.raises(ValueError, match=without_units):
        InfluentExpression(model, Q=1.0, T=15.0, composition={"A": 1.0})
    with pytest.raises(ValueError, match=r"T is in Celsius, but 288\.15 reads as kelvin; pass 15"):
        InfluentSeries.constant(model, Q=1.0, T=288.15, units={"T": "degC"}, A=1.0)
    with pytest.raises(ValueError, match=r"T is in Celsius, but 288\.15 reads as kelvin; pass 15"):
        InfluentExpression(model, Q=1.0, T=288.15, units={"T": "degC"}, composition={"A": 1.0})
    advised = InfluentSeries.constant(model, Q=1.0, T=15.0, units={"T": "degC"}, A=1.0)
    assert float(advised.T[0]) == pytest.approx(288.15, rel=1e-15)
    assert float(InfluentExpression(model, Q=1.0, T=288.15, composition={"A": 1.0}).T) == 288.15



def test_every_constructed_reactor_has_a_solve_route():
    """Each reactor built from ``conditions`` is also checked on its solve route."""
    assert set(_SOLVE_AT) == set(_CONSTRUCTED)


@pytest.mark.parametrize("scale", ["kelvin", "celsius"])
@pytest.mark.parametrize("reactor", sorted(_CONSTRUCTED))
def test_a_reactor_refuses_a_wrong_scale_assigned_later_or_given_to_one_solve(
    scale_pair, reactor, scale
):
    """``reactor.conditions = ...`` and ``solve(conditions=...)`` refuse 15 °C on
    the wrong scale as construction does, and leave the reactor's own conditions
    as they were."""
    model = scale_pair[0 if scale == "kelvin" else 1]
    built = _CONSTRUCTED[reactor](model, SpatialConditions.uniform(T=_on_scale(model, 20.0)))
    wrong = SpatialConditions.uniform(T=_on_other_scale(model, 15.0))
    message = rf"{reactor}: condition 'T' .*{_advice(model)}"
    with pytest.raises(ValueError, match=message):
        built.conditions = wrong
    with pytest.raises(ValueError, match=message):
        _SOLVE_AT[reactor](built, wrong)
    assert float(built.conditions.fields["T"][0]) == _on_scale(model, 20.0)


@pytest.mark.parametrize("scale", ["kelvin", "celsius"])
def test_a_particle_track_refuses_a_temperature_on_the_wrong_scale(scale_pair, scale):
    """One sample of a track on the wrong scale is refused; the advised value builds."""
    model = scale_pair[0 if scale == "kelvin" else 1]
    t = jnp.array([0.0, 1.0, 2.0])
    on, off = _on_scale(model, 20.0), _on_other_scale(model, 15.0)
    with pytest.raises(ValueError, match=rf"ParticleTrackReactor: condition 'T' .*{_advice(model)}"):
        aquakin.ParticleTrackReactor(model, aquakin.Track(t=t, fields={"T": jnp.array([on, off, on])}))
    advised = jnp.array([on, _on_scale(model, 15.0), on])
    track = aquakin.Track(t=t, fields={"T": advised})
    assert aquakin.ParticleTrackReactor(model, track).track is track


@pytest.mark.parametrize("scale", ["kelvin", "celsius"])
def test_a_cfd_step_refuses_a_cell_on_the_wrong_scale(scale_pair, scale):
    """One cell of three on the wrong scale is refused before the step; with the
    advised value the step is the same for the kelvin and the Celsius model."""
    model = scale_pair[0 if scale == "kelvin" else 1]
    cfd = aquakin.CFDReactor(model)
    C = np.tile([1.0, 0.0], (3, 1))
    on = _on_scale(model, 20.0)
    with pytest.raises(ValueError, match=rf"CFDReactor\.step: condition 'T' .*{_advice(model)}"):
        cfd.step(C, {"T": np.array([on, _on_other_scale(model, 15.0), on])}, 0.1)
    stepped = cfd.step(C, {"T": np.array([on, _on_scale(model, 15.0), on])}, 0.1)
    other = scale_pair[1 if scale == "kelvin" else 0]
    reference = aquakin.CFDReactor(other).step(
        C, {"T": np.array([_on_scale(other, c) for c in (20.0, 15.0, 20.0)])}, 0.1
    )
    np.testing.assert_allclose(np.asarray(stepped), np.asarray(reference), rtol=1e-10, atol=0)


@pytest.mark.parametrize("scale", ["kelvin", "celsius"])
def test_a_unit_temperature_parameter_on_the_wrong_scale_is_refused(scale_pair, scale):
    """``"<unit>.T"`` is kelvin whatever the model's scale: 15 is refused when a
    solve or a derivative receives it, and the advised 288.15 gives the tank
    built at 15 °C."""
    model = scale_pair[0 if scale == "kelvin" else 1]
    plant = _tank(model, static_celsius=30.0)
    params = plant.parameter_values()
    i = plant.parameter_index("tank.T")
    message = r"the plant parameter 'tank\.T' is in kelvin, but 15\.0 reads as Celsius; pass 288\.15"
    with pytest.raises(ValueError, match=message):
        plant.derivative(_STATE, params.at[i].set(15.0))
    with pytest.raises(ValueError, match=message):
        plant.solve((0.0, 1.0), params=params.at[i].set(15.0))
    advised = _derivative(plant, params.at[i].set(288.15))
    np.testing.assert_allclose(
        advised, _derivative(_tank(model, static_celsius=15.0)), rtol=1e-12, atol=1e-15
    )


@pytest.mark.parametrize("scale", ["kelvin", "celsius"])
def test_an_influent_temperature_expression_on_the_wrong_scale_is_refused(scale_pair, scale):
    """An ``InfluentExpression`` T written as an expression of time is read on its
    declared scale, kelvin unless ``units`` say degC, whatever the model's; the
    advised expression holds 15 °C at t = 0 in kelvin."""
    model = scale_pair[0 if scale == "kelvin" else 1]
    with pytest.raises(ValueError, match=r"T, without units=\{'T': 'degC'\}, is in kelvin, but 15\.0 reads as Celsius; pass 288\.15"):
        InfluentExpression(model, Q=1.0, T="15 + 2*sin(2*pi*t)", composition={"A": 1.0})
    with pytest.raises(ValueError, match=r"T is in Celsius, but 288\.15 reads as kelvin; pass 15"):
        InfluentExpression(
            model, Q=1.0, T="288.15 + 2*sin(2*pi*t)", units={"T": "degC"}, composition={"A": 1.0}
        )
    for feed in (
        InfluentExpression(model, Q=1.0, T="288.15 + 2*sin(2*pi*t)", composition={"A": 1.0}),
        InfluentExpression(
            model, Q=1.0, T="15 + 2*sin(2*pi*t)", units={"T": "degC"}, composition={"A": 1.0}
        ),
    ):
        assert float(feed.at(0.0).scalars["T"]) == pytest.approx(288.15, rel=1e-14)
