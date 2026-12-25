"""A digester run far from the temperature its kinetics hold at warns (#1889).

``adm1``'s kinetic constants are the 35 °C values whatever ``T`` is, so an
unheated digester looks as healthy as a heated one. The rule reads the growth
rates themselves: a methane producer that grows as fast at the running ``T`` as
at the model's default does not follow the temperature. No number changes.
"""

import dataclasses
import warnings

import jax
import numpy as np
import pytest

import aquakin
from aquakin.core.methanogens import (
    DIGESTER_TEMPERATURE_MARGIN,
    DigesterTemperatureWarning,
    temperature_blind_digesters,
    temperature_blind_producers,
)
from aquakin.plant import CSTRUnit, Plant
from aquakin.plant.digester import ADM1DigesterUnit
from aquakin.plant.spec import check_spec
from aquakin.plant.state_checks import check_solve_start

T_35C = 308.15
FEED = {"X_ch": 10.0, "X_pr": 13.0, "X_li": 7.0, "X_I": 15.0, "S_IC": 0.04, "S_IN": 0.03, "S_cat": 0.04}


def _names(model):
    return [p.name for p in temperature_blind_producers(model)]


RUNS = {
    "steady_state": lambda plant: plant.steady_state(),
    "run_to_steady_state": lambda plant: plant.run_to_steady_state(),
    "solve": lambda plant: plant.solve(t_span=(0.0, 0.1)),
    "forward_fast": lambda plant: plant.solve(t_span=(0.0, 0.1), forward_fast=True),
}


def _digester_plant(model, T):
    plant = Plant("works", time_unit="d")
    plant.add_unit(ADM1DigesterUnit("digester", model, volume=3400.0, input_port_names=["in"],
                                    conditions={"T": T}))
    plant.add_influent("feed", model.influent(FEED, Q=180.0), to="digester.in")
    return plant


def _run_warnings(model, T, run="steady_state"):
    """The temperature warnings of running a digester at ``T``."""
    plant = _digester_plant(model, T)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        RUNS[run](plant)
    return [w for w in caught if w.category is DigesterTemperatureWarning]


@pytest.fixture(scope="module")
def corrected(tmp_path_factory):
    """adm1 with a temperature factor written in its hydrogen uptake rate, as a
    user's model may have it: nothing is declared as a temperature correction."""
    path = tmp_path_factory.mktemp("models") / "adm1_theta.yaml"
    path.write_text(
        "model:\n  name: adm1_theta\n  extends: adm1\n"
        "expressions:\n"
        '  rho_h2: "k_m_h2 * 1.05 ** ({T} - 308.15) * [S_h2] / (K_S_h2 + [S_h2]) * [X_h2] * inhib_h2"\n'
    )
    return aquakin.load_model_from_file(str(path))


def test_adm1s_hydrogen_consumers_do_not_follow_the_temperature(adm1):
    """Only h2 is named: the acetate consumers change with T through the free
    ammonia that inhibits them, and grow faster in the cold, not slower."""
    assert _names(adm1) == ["h2"]
    fields = adm1.default_conditions()
    C, params = adm1.default_concentrations(), adm1.default_parameters()
    i = adm1.reaction_names.index("uptake_acetate")
    cold, warm = (float(np.asarray(adm1.rates(C, params, fields.with_(T=T).fields, 0))[i])
                  for T in (T_35C - 10.0, T_35C))
    assert cold / warm == pytest.approx(1.247, abs=0.001)


def test_a_factor_written_in_the_rates_counts_as_following(corrected):
    """No declared correction, but the rate changes, so nothing is named."""
    assert not corrected.temperature_corrections
    assert _names(corrected) == []


@pytest.mark.parametrize("run", RUNS)
def test_a_cold_digester_warns_once_at_the_callers_line(adm1, run):
    """Every way to run a plant warns, once: a steady state found by a solve
    does not repeat the solve's warning."""
    (found,) = _run_warnings(adm1, 298.15, run)
    message = str(found.message)
    for part in ("unit 'digester'", "T = 298.15", "T = 308.15", "(h2)", "adm1"):
        assert part in message
    assert found.filename == __file__


@pytest.mark.parametrize("offset", [-DIGESTER_TEMPERATURE_MARGIN, 0.0, DIGESTER_TEMPERATURE_MARGIN])
def test_the_mesophilic_range_is_silent(adm1, offset):
    assert _run_warnings(adm1, T_35C + offset) == []


def test_a_model_that_follows_the_temperature_is_silent(corrected):
    assert _run_warnings(corrected, 298.15) == []


def test_the_message_names_the_line_that_silences_it(adm1):
    """The line in the message, run as written, silences the warning."""
    (found,) = _run_warnings(adm1, 298.15)
    line = "warnings.filterwarnings('ignore', category=aquakin.DigesterTemperatureWarning)"
    assert line in str(found.message)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exec(line, {"warnings": warnings, "aquakin": aquakin})
        _digester_plant(adm1, 298.15).solve(t_span=(0.0, 0.1))
    assert [w for w in caught if w.category is DigesterTemperatureWarning] == []


def test_the_check_reports_it_without_a_solve(adm1):
    """``plant.check`` says it as advice (``ok`` stays true), prints it, and the
    check reply the editor and the MCP tool read carries it."""
    plant = _digester_plant(adm1, 298.15)
    result = plant.check()
    assert result.ok
    (message,) = result.warnings
    assert "unit 'digester' runs at T = 298.15" in message
    assert message in result.summary()
    assert message in check_spec(plant.to_spec())["warnings"]
    assert _digester_plant(adm1, T_35C).check().warnings == []


def test_the_check_reads_a_model_in_celsius_on_its_own_scale(adm1):
    """A unit reports its temperature in kelvin; a model whose T is in Celsius
    is compared in Celsius: a digester at 35 °C is silent, one at 25 °C is not."""
    celsius = dataclasses.replace(
        adm1, condition_units={**adm1.condition_units, "T": "degC"},
        _condition_defaults={**adm1.condition_defaults(), "T": 35.0})
    assert celsius.default_conditions().fields["T"][0] == 35.0
    assert _digester_plant(celsius, 35.0).check().warnings == []
    (message,) = _digester_plant(celsius, 25.0).check().warnings
    assert "runs at T = 25," in message


@pytest.mark.parametrize("T, expected", [(298.15, 1), (T_35C, 0)])
@pytest.mark.parametrize("run", ["steady_state", "run_to_steady_state"])
def test_a_digester_that_follows_its_feed_is_checked_in_the_steady_state(adm1, run, T, expected):
    """A plain tank running adm1 takes the feed's temperature, which its
    parameters do not say, so the returned state is where it is checked."""
    plant = Plant("works", time_unit="d")
    plant.add_unit(CSTRUnit("tank", adm1, volume=3400.0, input_port_names=["in"],
                            conditions={"T": T_35C}))
    plant.add_influent("feed", adm1.influent(FEED, Q=180.0, T=T), to="tank.in")
    assert plant.check().warnings == []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        RUNS[run](plant)
    found = [w for w in caught if w.category is DigesterTemperatureWarning]
    assert len(found) == expected


def test_a_place_without_a_readable_temperature_is_skipped(adm1):
    """No ``T`` among the conditions, or one that is traced under a gradient."""
    assert temperature_blind_digesters([("unit 'd'", adm1, {}, 0)]) is None
    said = []

    def f(T):
        said.append(temperature_blind_digesters([("unit 'd'", adm1, {"T": T}, 0)]))
        return T

    jax.grad(f)(298.15)
    assert said == [None]
    assert temperature_blind_digesters([("unit 'd'", adm1, {"T": 298.15}, 0)]) is not None


def test_a_model_is_probed_once_and_again_when_its_defaults_change(adm1, monkeypatch):
    """The probe runs the rates uncompiled, far slower than the solve it goes
    with, so only the first solve pays for it. An edited default is probed anew:
    without the hydrogen consumers' growth there is nothing to compare."""
    model = dataclasses.replace(adm1)
    calls = []
    rates = type(model).rates
    monkeypatch.setattr(type(model), "rates",
                        lambda self, *a: (calls.append(1), rates(self, *a))[1])
    plant = _digester_plant(model, 298.15)
    params = plant.default_parameters()
    for _ in range(3):
        with pytest.warns(DigesterTemperatureWarning):
            check_solve_start(plant, params)
    assert len(calls) == 2  # the default temperature and the cooler one, once
    changed = model.default_parameters().at[model.param_index["k_m_h2"]].set(0.0)
    monkeypatch.setattr(model, "_default_parameters", changed)
    assert _names(model) == [] and len(calls) == 4


def _aeration_plant():
    """A plant whose model reads its own parameters for the methane content of
    its species, so finding its digesters evaluates the model."""
    model = aquakin.load_model("asm1")
    plant = Plant("works", time_unit="d")
    plant.add_unit(CSTRUnit("tank", model, volume=1000.0, input_port_names=["in"],
                            conditions={"T": 293.15}))
    plant.add_influent("feed", model.influent({"SS": 60.0}, Q=500.0), to="tank.in")
    return plant


@pytest.mark.parametrize("traced", ["params", "y0", "neither"])
@pytest.mark.parametrize("run", ["steady_state", "solve"])
def test_a_run_inside_a_trace_is_not_stopped_by_the_check(run, traced):
    """Under ``jax.grad`` or ``jax.jit`` even a constant is traced, and the
    check reads the model with NumPy."""
    plant = _aeration_plant()
    params, y0 = plant.default_parameters(), plant.initial_state()
    options = {"t_span": (0.0, 0.1)} if run == "solve" else {}

    def end(scale):
        p = params * scale if traced == "params" else params
        y = y0 * scale if traced == "y0" else y0
        return getattr(plant, run)(params=p, y0=y, **options).state * scale

    assert jax.eval_shape(end, 1.0).shape[-1] == y0.shape[0]


def test_a_cold_digester_warns_inside_a_trace_with_concrete_parameters(adm1, monkeypatch):
    """The parameters are known there, so the warning is as outside. The model
    is probed inside the trace: the probe's own cache is emptied first."""
    monkeypatch.setattr("aquakin.core.methanogens._BLIND", {})
    plant = _digester_plant(adm1, 298.15)
    params = plant.default_parameters()
    with pytest.warns(DigesterTemperatureWarning, match="T = 298.15"):
        jax.eval_shape(lambda scale: plant.steady_state(params).state * scale, 1.0)
