"""A named constant that sets when a ``step()`` switches (#1912).

The derivative of a solve by a switch time is the jump that moves with the
switch, which no route carries, so it read as exactly 0. Every entry point that
differentiates by named parameters refuses it; a solve and a profile, which need
no derivative by it, take it.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import (
    CSTRUnit,
    ExpressionController,
    InfluentExpression,
    Plant,
    PlantObservable,
    SetpointSplitter,
    plant_fisher_information,
    plant_profile_likelihood,
)
from aquakin.plant.switch_constants import switch_parameters

_T = np.array([4.0, 8.0, 12.0])
_WINDOW = dict(t_span=(0.0, 12.0), t_eval=jnp.asarray(_T))
_LOAD = [PlantObservable("tank.out", ("A",))]


def _plant(model, feed="1 + dA*step(t - ton)"):
    """A tank whose feed steps up by ``dA`` at ``ton`` (closed form below)."""
    p = Plant("p", time_unit="s")
    p.add_unit(CSTRUnit("tank", model, volume=100.0, input_port_names=["inlet"],
                        conditions={"T": 293.15}))
    p.add_influent("feed", InfluentExpression(
        model, Q=10.0, composition={"A": feed}, constants={"dA": 5.0, "ton": 7.0}),
        to="tank.inlet")
    return p


def _outlet(ton, dA=5.0):
    """A in the tank from its default 1: dilution 0.1 and decay 0.1 per second."""

    def rise(s):
        return 0.5 * (1.0 - np.exp(-0.2 * np.maximum(s, 0.0)))

    return np.exp(-0.2 * _T) + rise(_T) + dA * rise(_T - ton)


def test_a_plant_names_its_switch_parameters_from_every_source(simple_model):
    """From an influent, a scheduled setpoint and a control law; a law's level
    (a ``step`` of a measurement) sets when it switches too."""
    p = _plant(simple_model)
    p.add_unit(SetpointSplitter(
        "split", simple_model, output_port_flows={"waste": "q0 + 1*step(t - tw)"},
        remainder_port="eff", constants={"q0": 1.0, "tw": 3.0}))
    p.connect("tank", "split")
    p.add_unit(ExpressionController(
        "ctrl", signal_name="u", model=simple_model,
        law="gain*step([A] - level) + step(t - tc)",
        constants={"gain": 2.0, "level": 0.4, "tc": 2.0}))
    assert switch_parameters(p) == ["ctrl.level", "ctrl.tc", "feed.ton", "split.tw"]


_REFUSED = r"'feed.ton' in {} sets when a step\(\) switches.*1/\(1 \+ exp\(-\(t - ton\)/w\)\)"


@pytest.mark.parametrize(
    "call",
    [
        lambda p, wrt: p.solve_sensitivity(None, wrt, **_WINDOW),
        lambda p, wrt: p.dynamic_sensitivity(
            output_fn=lambda s: s.C_named("tank", "A"), wrt=wrt, mode="reverse", **_WINDOW),
        lambda p, wrt: p.dynamic_sensitivity(
            output_fn=lambda s: s.C_named("tank", "A"), wrt=wrt, mode="forward", **_WINDOW),
        lambda p, wrt: p.dynamic_dgsm(
            np.array([[4.0, 6.0]] * len(wrt)), output_fn=lambda s: s.C_named("tank", "A"),
            wrt=wrt, n_samples=2, **_WINDOW),
    ],
    ids=["solve_sensitivity", "reverse", "forward", "dgsm"],
)
def test_a_sensitivity_by_a_switch_time_is_refused(simple_model, call):
    with pytest.raises(ValueError, match=_REFUSED.format("wrt")):
        call(_plant(simple_model), ["feed.dA", "feed.ton"])


def test_fits_and_information_by_a_switch_time_are_refused(simple_model):
    p, free = _plant(simple_model), ["feed.dA", "feed.ton"]
    refused = _REFUSED.format("free_params")
    with pytest.raises(ValueError, match=refused):
        p.calibrate(_outlet(7.0), _T, free, observables=_LOAD)
    with pytest.raises(ValueError, match=refused):
        plant_fisher_information(p, _LOAD, _T, free, sigma=0.01)
    # A second run's plant is checked too, whatever the first one's pattern.
    smooth = _plant(simple_model, "1 + dA/(1 + exp(-(t - ton)/0.1))")
    with pytest.raises(ValueError, match=refused):
        plant_fisher_information([smooth, p], _LOAD, [_T, _T], free, sigma=0.01)


def test_the_other_parameters_and_a_solve_are_as_before(simple_model):
    """A solve at another switch time, and the derivative by the step's size."""
    p = _plant(simple_model)
    tight = dict(rtol=1e-10, atol=1e-12)
    for ton in (5.0, 7.0):
        A = p.solve(params=p.parameter_values({"feed.ton": ton}), **_WINDOW, **tight)
        np.testing.assert_allclose(A.C_named("tank", "A"), _outlet(ton), rtol=1e-8)
    S = p.dynamic_sensitivity(output_fn=lambda s: s.C_named("tank", "A"), wrt=["feed.dA"],
                              **_WINDOW, **tight)
    np.testing.assert_allclose(np.asarray(S)[:, 0], _outlet(7.0, 1.0) - _outlet(7.0, 0.0),
                               rtol=1e-6, atol=1e-12)


def test_a_switch_time_can_be_profiled(simple_model):
    """The profile pins the switch at each grid value and refits the rest, so
    it finds the time with no derivative by it."""
    data = _outlet(6.0, 5.0)
    prof = plant_profile_likelihood(
        _plant(simple_model), data, _T, ["feed.dA", "feed.ton"], profile_param="feed.ton",
        grid=np.array([5.0, 5.5, 6.0, 6.5, 7.0]), observables=_LOAD, sigma=0.01, loss="nll",
        t_span=(0.0, 12.0), optimizer=aquakin.OptimizerConfig(n_starts=1),
    )
    assert prof.mle == pytest.approx(6.0)
    assert np.argmin(prof.loss) == 2


def test_a_plant_names_the_constants_that_make_a_value_jump(simple_model):
    """``mod`` and ``floor`` jump too, in each language; one whose jump cancels
    is not named (#1967)."""
    p = Plant("p", time_unit="s")
    p.add_unit(CSTRUnit("tank", simple_model, volume=100.0, input_port_names=["inlet"],
                        conditions={"T": 293.15}))
    p.add_influent("feed", InfluentExpression(
        simple_model, Q=10.0, composition={"A": "mod(t, P)", "B": "1 + sin(2*pi*mod(t, R)/R)"},
        constants={"P": 3.0, "R": 3.0}), to="tank.inlet")
    p.add_unit(SetpointSplitter(
        "split", simple_model, output_port_flows={"waste": "1 + floor(t/tw)"},
        remainder_port="eff", constants={"tw": 3.0}))
    p.connect("tank", "split")
    p.add_unit(ExpressionController(
        "ctrl", signal_name="u", model=simple_model, law="[A]*mod(t, tc)", constants={"tc": 2.0}))
    assert switch_parameters(p) == ["ctrl.tc", "feed.P", "split.tw"]


def _periodic(model, feed):
    p = Plant("p", time_unit="s")
    p.add_unit(CSTRUnit("tank", model, volume=100.0, input_port_names=["inlet"],
                        conditions={"T": 293.15}))
    p.add_influent("feed", InfluentExpression(
        model, Q=10.0, composition={"A": feed}, constants={"P": 3.0}), to="tank.inlet")
    return p


def test_a_period_is_refused_only_where_the_feed_jumps(simple_model):
    """A sawtooth's period is refused by a sensitivity and a fit. The period of a
    feed that does not jump is taken by both: the sensitivity is a central
    difference's, and the fit finds the period its data were made with."""
    saw = _periodic(simple_model, "mod(t, P)")
    out = lambda s: s.C_named("tank", "A")
    refused = r"'feed.P' in {} sets when .* a floor\(\) or mod\(\) makes a value jump"
    with pytest.raises(ValueError, match=refused.format("wrt")):
        saw.dynamic_sensitivity(output_fn=out, wrt=["feed.P"], **_WINDOW)
    with pytest.raises(ValueError, match=refused.format("free_params")):
        saw.calibrate(_outlet(7.0), _T, ["feed.P"], observables=_LOAD)

    wave = _periodic(simple_model, "1 + sin(2*pi*mod(t, P)/P)")
    tight = dict(rtol=1e-10, atol=1e-12)

    def at(P):
        sol = wave.solve(params=wave.parameter_values({"feed.P": P}), **_WINDOW, **tight)
        return np.asarray(out(sol))

    S = wave.dynamic_sensitivity(output_fn=out, wrt=["feed.P"], **_WINDOW, **tight)
    np.testing.assert_allclose(np.asarray(S)[:, 0], (at(3.001) - at(2.999)) / 0.002, rtol=1e-4)
    fit = wave.calibrate(
        at(3.0)[:, None], _T, ["feed.P"], observables=_LOAD, loss="nll", sigma=0.01,
        t_span=(0.0, 12.0), params=wave.parameter_values({"feed.P": 3.05}),
        optimizer=aquakin.OptimizerConfig(n_starts=1))
    assert fit.params_named["feed.P"] == pytest.approx(3.0, abs=1e-3)
