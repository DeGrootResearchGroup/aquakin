"""A collapsed step size names the rate that made it collapse (#1821).

At the state the collapsed step started from, the reactor and the plant rank
their processes by elasticity (``aquakin.integrate.collapse``). A rate with a
pole there changes by more than itself within the solve's tolerance, so the
error names it and leaves out the advice to iterate the stage solve longer
(``persistent_newton``), which cannot carry a step past a pole. The bounded
metal-phosphate model's iron kink, where that advice does help, keeps it
(``test_precipitation_equilibrium.py``).
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.integrate._solver import StepCollapseError
from aquakin.integrate.collapse import ProcessSensitivity, diagnose_collapse, process_sensitivity
from aquakin.plant import InfluentSeries, Plant
from aquakin.plant.cstr import CSTRUnit

#: B -> A at k / (1 - A): from A = 0 with k = 0.5, (1 - A)^2 = 1 - t, so A
#: reaches 1 and the rate grows without bound at t = 1.
POLE_MODEL = """
model:
  name: pole
  version: "1.0"
  description: "A rate law with a pole at A = 1."
  references: []
species:
  - {name: A, units: g/m3, default_concentration: 0.0}
  - {name: B, units: g/m3, default_concentration: 5.0}
conditions:
  - {name: T, units: K, default: 293.15}
reactions:
  - name: towards_the_pole
    rate: "k / (1 - [A])"
    parameters:
      k: {value: 0.5, units: "1/d", bounds: [0.01, 10.0]}
    stoichiometry: {A: +1, B: -1}
"""

PERSISTENT = "persistent_newton"


@pytest.fixture
def pole_model(tmp_path: Path):
    path = tmp_path / "pole.yaml"
    path.write_text(POLE_MODEL)
    return aquakin.load_model_from_file(path)


def _collapse(solve):
    with pytest.raises(StepCollapseError) as info:
        solve()
    return info.value


def test_a_reactor_collapse_at_a_pole_names_the_process_and_not_persistent_newton(pole_model):
    """The batch solve stops just short of t = 1, where the rate's pole is:
    the error names the process, says its rate changes by more than itself
    within the tolerance, and does not advise ``persistent_newton``. It
    carries the time and the state it stopped at, with A next to the pole."""
    reactor = aquakin.BatchReactor(
        pole_model,
        aquakin.SpatialConditions.uniform(T=293.15),
        settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(max_steps=2_000)),
    )
    error = _collapse(lambda: reactor.solve(pole_model.concentrations({"B": 5.0}), (0.0, 2.0)))
    message = str(error)
    assert "process 'towards_the_pole'" in message
    assert "changes by more than itself within one step" in message
    assert PERSISTENT not in message
    assert error.t == pytest.approx(1.0, abs=1e-6)
    a = float(np.asarray(error.state)[pole_model.species_index["A"]])
    assert 0.999 < a < 1.0


def _pole_tank(pole_model):
    plant = Plant("pole_tank", time_unit="d")
    plant.add_unit(
        CSTRUnit(name="tank", model=pole_model, volume=1.0, input_port_names=["inlet"], conditions={"T": 293.15})
    )
    C0 = pole_model.concentrations({"B": 5.0})
    feed = InfluentSeries(t=jnp.asarray([0.0, 1.0]), Q=jnp.zeros(2), C=jnp.tile(C0, (2, 1)), model=pole_model)
    plant.add_influent("feed", feed, to="tank.inlet")
    return plant, plant.initial_state({"tank": C0})


@pytest.mark.parametrize("forward_fast", [False, True], ids=["diffrax", "forward_fast"])
def test_a_plant_collapse_names_the_unit_the_process_runs_in(pole_model, forward_fast):
    """The same pole in a closed tank: the plant solve's error names the
    process and the tank, from the tank's own reaction point, on the diffrax
    path and on the lean ``forward_fast`` loop (which stops on its step floor)."""
    plant, y0 = _pole_tank(pole_model)
    error = _collapse(
        lambda: plant.solve(
            (0.0, 2.0),
            y0=y0,
            forward_fast=forward_fast,
            integrator=aquakin.IntegratorConfig(max_steps=2_000),
        )
    )
    message = str(error)
    assert "process 'towards_the_pole' in unit 'tank'" in message
    assert PERSISTENT not in message


def _place(where, names, rates, elasticity):
    return ProcessSensitivity(where, tuple(names), np.asarray(rates, float), np.asarray(elasticity, float))


def test_the_diagnosis_ranks_by_elasticity_and_ignores_negligible_rates():
    """The sharpest live rate is named; a rate below a billionth of the
    largest is not ranked (a rate through zero has an unbounded elasticity);
    the largest rate is named too when it is another process; a rate is past
    resolving only when its elasticity times rtol exceeds 1."""
    places = [
        _place("a", ["big", "tiny"], [100.0, 1e-12], [1.0, 1e9]),
        _place("b", ["sharp"], [5.0], [2e5]),
        _place("c", ["idle"], [0.0], [0.0]),
        _place("d", ["calm"], [1.0], [0.5]),
    ]
    resolvable = diagnose_collapse(places, rtol=1e-6)
    assert "process 'sharp' in unit 'b'" in resolvable.text
    assert "the largest rate is process 'big' in unit 'a'" in resolvable.text
    assert not resolvable.unresolvable
    assert diagnose_collapse(places, rtol=1e-3).unresolvable
    assert diagnose_collapse([_place("", ["none"], [0.0], [0.0])], rtol=1e-6) is None


#: Two processes, one with a negative power of S and one that consumes X, under
#: a positivity limiter that throttles a process as a reactant falls below 1e-3.
EDGE_MODEL = """
model:
  name: edges
  version: "1.0"
  description: "A negative power of a species, and a limited consumer."
  references: []
species:
  - {name: A, units: g/m3, default_concentration: 1.0}
  - {name: S, units: g/m3, default_concentration: 1.0}
  - {name: X, units: g/m3, default_concentration: 1.0}
conditions:
  - {name: T, units: K, default: 293.15}
positivity_limiter:
  threshold: 1.0e-3
reactions:
  - name: inverse_root
    rate: "k1 * [A] * (1 + [S] ** (-0.5))"
    parameters:
      k1: {value: 1.0, units: "1/d"}
    stoichiometry: {A: -1}
  - name: consumer
    rate: "k2 * [A]"
    parameters:
      k2: {value: 100.0, units: "1/d"}
    stoichiometry: {X: -1}
"""


@pytest.fixture
def edge_model(tmp_path: Path):
    path = tmp_path / "edges.yaml"
    path.write_text(EDGE_MODEL)
    return aquakin.load_model_from_file(path)


def _sensitivity(model, **state):
    C = model.concentrations(state)
    fields = aquakin.SpatialConditions.uniform(T=293.15).fields
    return process_sensitivity("", model, C, model.default_parameters(), fields)


def test_a_rate_infinite_at_a_zero_species_is_named_and_not_an_assertion(edge_model):
    """At S = 0 the rate ``[S] ** (-0.5)`` is infinite and its elasticity
    ``0 * inf``. The diagnosis names that process as unresolvable, rather than
    failing on its own bookkeeping (which would replace the
    ``StepCollapseError`` the user should see)."""
    place = _sensitivity(edge_model, A=1.0, S=0.0, X=1.0)
    assert np.isinf(place.rates[0])
    diagnosis = diagnose_collapse([place], rtol=1e-6)
    assert "process 'inverse_root' has a rate of inf" in diagnosis.text
    assert diagnosis.unresolvable


def test_the_ranking_sees_the_rates_after_the_positivity_limiter(edge_model):
    """With X far below the limiter's threshold the consumer runs at ~1e-9 of
    its unlimited 100/d, so it is neither the largest rate nor ranked: the
    diagnosis sees the rates the solve integrates."""
    place = _sensitivity(edge_model, A=1.0, S=1.0, X=1e-12)
    assert place.rates[1] == pytest.approx(100.0 * 1e-9)
    text = diagnose_collapse([place], rtol=1e-6).text
    assert "process 'inverse_root'" in text
    assert "consumer" not in text


def test_non_finite_rates_and_nan_elasticities_never_win_or_raise():
    """An infinite or NaN rate is named as the culprit; a NaN elasticity
    ranks below a finite one, so the sharp finite rate is named and judged
    unresolvable."""
    for bad in (np.inf, np.nan):
        diagnosis = diagnose_collapse([_place("u", ["bad", "ok"], [bad, 1.0], [1.0, 1.0])], rtol=1e-6)
        assert "process 'bad' in unit 'u' has a rate of" in diagnosis.text
        assert diagnosis.unresolvable
    diagnosis = diagnose_collapse([_place("u", ["nan", "sharp"], [1.0, 1.0], [np.nan, 1e9])], rtol=1e-6)
    assert "the most sharply turning rate is process 'sharp'" in diagnosis.text
    assert diagnosis.unresolvable
