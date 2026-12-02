"""A unit's operating settings are plant parameters, ``"<unit>.<setting>"``.

A unit names the settings that are parameters in
``FlowParameterized.parameter_settings``; the plant seeds each one's slot with
the setting and the unit reads the live value from the parameter vector. For
every such unit the plant here is built twice: once at the setting's value and
once at another. Setting the parameter of the first to the other value must give
exactly the right-hand side and the streams of the second (so the parameter is
read everywhere the setting was), and the derivative with respect to it must
equal a central finite difference.

The closed-form tests below then follow three of them through a steady state:
the MBR's wasting flow (its SRT), a DO controller's setpoint and a fixed dose
flow.
"""

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import (
    Aeration,
    ChlorineContactUnit,
    CSTRUnit,
    DosingUnit,
    HeadspaceDigesterUnit,
    HydraulicDelayUnit,
    IdealClarifier,
    IdealThickener,
    MBRUnit,
    Plant,
    Reagent,
    StorageTank,
    UVUnit,
    storage_report,
)
from aquakin.plant.dosing import dose_flow_series
from aquakin.plant.influent import InfluentSeries
from tests.helpers import constant_feed

T_REF = {"T": 293.15}


def _plant(model, unit, to, *downstream, connect=(), C=(1.0, 2.0)):
    """A plant on the seconds clock: ``unit`` fed ``Q = 10`` of ``C`` on ``to``,
    then the ``downstream`` units wired by ``connect``."""
    plant = Plant("p", time_unit="s")
    plant.add_unit(unit)
    for d in downstream:
        plant.add_unit(d)
    for src, dst in connect:
        plant.connect(src, dst)
    plant.add_influent("feed", constant_feed(model, Q=10.0, C=C), to=to)
    return plant


def _tank(model, aeration=None):
    return CSTRUnit(
        name="tank",
        model=model,
        volume=100.0,
        input_port_names=["inlet"],
        conditions=T_REF,
        aeration=aeration,
    )


def _mbr(m, **s):
    unit = MBRUnit(
        name="mbr",
        model=m,
        volume=100.0,
        conditions=T_REF,
        particulate_species=["B"],
        initial_fouling=0.3,
        **{
            "waste_flow": 2.0,
            "rejection": 0.999,
            "membrane_area": 5.0,
            "fouling_rate": 0.1,
            "fouling_relax": 0.05,
            **s,
        },
    )
    return _plant(m, unit, "mbr.feed")


def _do_loop(m, do_setpoint=2.0):
    aeration = Aeration(species="A", do_setpoint=do_setpoint, do_sat=4.0)
    plant = Plant("p", time_unit="s")
    plant.add_unit(_tank(m, aeration))
    plant.add_influent("feed", constant_feed(m), to="tank.inlet")
    return plant


def _dose(m, **s):
    unit = DosingUnit("dose", Reagent.from_species(m, A=5.0), **s)
    return _plant(m, unit, "dose.in", _tank(m), connect=[("dose.out", "tank.inlet")])


def _fixed_dose(m, flow=0.5):
    return _dose(m, flow=flow)


def _feedback_dose(m, setpoint=0.4):
    return _dose(m, setpoint=setpoint, measured_species="A", sensor="tank")


def _storage(m, **s):
    return _plant(m, StorageTank("store", m, volume=50.0, **s), "store.in")


def _fixed_release(m, output_flow=7.0):
    return _storage(m, output_flow=output_flow)


def _level_control(m, **s):
    return _storage(m, **{"level_setpoint": 20.0, "level_gain": 0.5, "output_flow_bias": 8.0, **s})


def _uv(m, intensity=3.5):
    unit = UVUnit("uv", m, volume=1.0, intensity=intensity, d10=6.0, inlet_density=1.0e6)
    return _plant(m, unit, "uv.in")


def _chlorine(m, dose=2.0):
    unit = ChlorineContactUnit(
        "cl", m, volume=10.0, dose=dose, ct_per_log=1.0, decay_rate=0.01, initial_residual=0.5
    )
    return _plant(m, unit, "cl.in")


def _thickener(m, **s):
    unit = IdealThickener(
        "thick",
        m,
        settling_species=("B",),
        tss_species=("B",),
        tss_factor=1.0,
        **{"target_tss_percent": 0.01, "tss_removal_percent": 98.0, **s},
    )
    return _plant(m, unit, "thick.inlet")


def _clarifier(m, capture_efficiency=0.9):
    unit = IdealClarifier(
        "clar",
        m,
        underflow_Q=2.0,
        capture_efficiency=capture_efficiency,
        particulate_species=["B"],
    )
    return _plant(m, unit, "clar.inlet")


def _delay(m, tau=0.5):
    return _plant(m, HydraulicDelayUnit("delay", m, tau=tau, initial_flow=5.0), "delay.in")


def _digester(core, **s):
    unit = HeadspaceDigesterUnit(
        name="dig",
        model=core,
        volume=2000.0,
        gas_volume=200.0,
        conditions={"T": 308.15, "pH": 7.1},
        **{"kla": 200.0, "k_p": 5.0e4, **s},
    )
    plant = Plant("p", time_unit="d")
    plant.add_unit(unit)
    feed = core.default_concentrations()
    plant.add_influent(
        "feed",
        InfluentSeries(
            t=jnp.asarray([0.0, 10.0]),
            Q=jnp.asarray([100.0, 100.0]),
            C=jnp.stack([feed, feed]),
            model=core,
        ),
        to="dig.inlet",
    )
    return plant


def _digester_state(plant):
    """The digester's default state with a headspace above the vent pressure
    (about 1.2 bar), so the biogas outflow (and so ``k_p``) is live."""
    y = plant.initial_state()
    n_gas = plant.units["dig"].state_size - plant.units["dig"].model.n_species
    return y.at[-n_gas:].set(200.0)


def _mbr_state(plant):
    """The MBR's default state with solids ``B = 2`` held, so ``rejection`` acts."""
    return plant.initial_state().at[1].set(2.0)


@dataclass
class Case:
    """One unit: its plant ``build(model, **settings)``, the names of the
    plant's operating parameters, and for each parameter the setting the plant
    is rebuilt with and a second value for it."""

    build: object
    names: list
    changes: dict  # parameter name -> (setting keyword, other value)
    model: str = "simple_model"
    times: tuple = (0.0,)
    state: object = None
    extra: dict = field(default_factory=dict)


CASES = {
    "mbr": Case(
        _mbr,
        [
            "mbr.fouling_rate",
            "mbr.fouling_relax",
            "mbr.waste_flow",
            "mbr.rejection",
            "mbr.membrane_area",
        ],
        {
            "mbr.waste_flow": ("waste_flow", 3.0),
            "mbr.rejection": ("rejection", 0.9),
            "mbr.membrane_area": ("membrane_area", 8.0),
            "mbr.fouling_rate": ("fouling_rate", 0.3),
            "mbr.fouling_relax": ("fouling_relax", 0.2),
        },
        state=_mbr_state,
    ),
    "do_setpoint": Case(
        _do_loop,
        ["tank_aeration.setpoint"],
        {"tank_aeration.setpoint": ("do_setpoint", 2.5)},
    ),
    "fixed_dose": Case(_fixed_dose, ["dose.flow"], {"dose.flow": ("flow", 0.8)}),
    "feedback_dose": Case(
        _feedback_dose,
        ["dose_dosing.setpoint"],
        {"dose_dosing.setpoint": ("setpoint", 0.6)},
    ),
    "fixed_release": Case(
        _fixed_release, ["store.output_flow"], {"store.output_flow": ("output_flow", 9.0)}
    ),
    "level_control": Case(
        _level_control,
        ["store.level_setpoint", "store.level_gain", "store.output_flow_bias"],
        {
            "store.level_setpoint": ("level_setpoint", 22.0),
            "store.level_gain": ("level_gain", 0.7),
            "store.output_flow_bias": ("output_flow_bias", 9.0),
        },
    ),
    "uv": Case(_uv, ["uv.intensity"], {"uv.intensity": ("intensity", 5.0)}),
    "chlorine": Case(_chlorine, ["cl.dose"], {"cl.dose": ("dose", 3.0)}),
    "thickener": Case(
        _thickener,
        ["thick.target_tss_percent", "thick.tss_removal_percent"],
        {
            "thick.target_tss_percent": ("target_tss_percent", 0.02),
            "thick.tss_removal_percent": ("tss_removal_percent", 90.0),
        },
    ),
    "ideal_clarifier": Case(
        _clarifier,
        ["clar.underflow_Q", "clar.capture_efficiency"],
        {"clar.capture_efficiency": ("capture_efficiency", 0.8)},
    ),
    "delay": Case(_delay, ["delay.tau"], {"delay.tau": ("tau", 0.25)}),
    "headspace_digester": Case(
        _digester,
        ["dig.kla", "dig.k_p"],
        {"dig.kla": ("kla", 150.0), "dig.k_p": ("k_p", 3.0e4)},
        model="plantwide_core",
        state=_digester_state,
    ),
    # The fill (t = 1) and decant (t = 22) phases of the small SBR's cycle.
    "sbr_storage": Case(
        None,
        ["sbr.feed_flow", "sbr.decant_flow"],
        {"sbr.feed_flow": ("feed_flow", 12.0), "sbr.decant_flow": ("decant_flow", 8.0)},
        model="sbr_model",
        times=(1.0, 22.0),
    ),
}


@pytest.fixture
def build(request):
    """``build(case, **settings)``: the case's plant at its settings."""

    def make(case, **settings):
        if case.build is None:  # the shared small SBR (conftest.py)
            return request.getfixturevalue("make_small_sbr_plant")(feed="storage", **settings)
        return case.build(request.getfixturevalue(case.model), **settings)

    return make


def _evaluate(plant, y, params, t):
    """The plant's RHS and every stream (flow, concentrations, scalars) at
    ``(t, y)``, as one vector."""
    parts = [plant.derivative(y, params, t=t)]
    for key, s in sorted(plant.outputs_at(jnp.asarray(t), y, params).items()):
        parts += [jnp.atleast_1d(s.Q), jnp.atleast_1d(s.C)]
        parts += [jnp.atleast_1d(v) for _, v in sorted(s.scalars.items())]
    return jnp.concatenate([jnp.ravel(p) for p in parts])


def _state(case, plant):
    return plant.initial_state() if case.state is None else case.state(plant)


def _operating_names(plant):
    models = {m.name for m in plant._ordered_models()}
    return [n for n in plant.parameter_names() if n.split(".")[0] not in models]


@pytest.mark.parametrize("case_id", list(CASES))
def test_each_setting_is_a_named_parameter_seeded_with_its_value(case_id, build):
    case = CASES[case_id]
    plant = build(case)
    assert _operating_names(plant) == case.names
    defaults = plant.default_parameters()
    for name in case.names:
        unit, setting = name.split(".", 1)
        expected = plant.units[unit]._flow_setpoints()[setting].default
        assert float(defaults[plant.parameter_index(name)]) == expected


@pytest.mark.parametrize("case_id", list(CASES))
def test_the_parameter_acts_exactly_as_the_setting(case_id, build):
    """The plant at the parameter's second value gives the RHS and streams of
    the plant rebuilt with that setting, to round-off."""
    case = CASES[case_id]
    plant = build(case)
    y = _state(case, plant)
    for name, (setting, value) in case.changes.items():
        rebuilt = build(case, **{setting: value})
        params = plant.parameter_values({name: value})
        for t in case.times:
            got = _evaluate(plant, y, params, t)
            want = _evaluate(rebuilt, y, rebuilt.default_parameters(), t)
            np.testing.assert_allclose(got, want, rtol=1e-12, atol=0, err_msg=f"{name} at t={t}")


@pytest.mark.parametrize("case_id", list(CASES))
def test_the_derivative_by_each_parameter_matches_a_finite_difference(case_id, build):
    """Forward-mode AD of the RHS and streams along one parameter against a
    central difference with a relative step of 1e-6 (truncation ~1e-12, round-off
    ~1e-10 relative), and the parameter moves something at one of the times."""
    case = CASES[case_id]
    plant = build(case)
    y = _state(case, plant)
    p0 = plant.default_parameters()
    for name in case.names:
        i = plant.parameter_index(name)
        e = jnp.zeros_like(p0).at[i].set(1.0)
        h = 1e-6 * max(abs(float(p0[i])), 1.0)
        moved = 0.0
        for t in case.times:

            def f(p, _t=t):
                return _evaluate(plant, y, p, _t)

            _, ad = jax.jvp(f, (p0,), (e,))
            fd = (f(p0 + h * e) - f(p0 - h * e)) / (2 * h)
            scale = float(jnp.max(jnp.abs(f(p0))))
            moved = max(moved, float(jnp.max(jnp.abs(ad))))
            np.testing.assert_allclose(
                ad, fd, rtol=1e-6, atol=1e-8 * scale, err_msg=f"{name} at t={t}"
            )
        assert moved > 0.0, f"{name} moves nothing at {case.times}"


def test_a_setting_out_of_its_mode_is_no_parameter(simple_model, make_small_sbr_plant):
    """A storage tank under level control has no ``output_flow`` parameter, one
    with a fixed release no level-controller ones, and a batch-fed SBR's
    ``feed_flow`` (which only checks its inlet) is none."""
    level = _operating_names(_level_control(simple_model))
    fixed = _operating_names(_fixed_release(simple_model))
    assert "store.output_flow" not in level
    assert fixed == ["store.output_flow"]
    assert _operating_names(make_small_sbr_plant(feed="batch")) == ["sbr.decant_flow"]


# --- through a steady state, against closed forms -----------------------------

Q, V, K, A_IN, B_IN = 10.0, 100.0, 0.1, 1.0, 2.0


def test_mbr_steady_solids_follow_the_wasting_flow(simple_model):
    """An MBR on ``A -> B`` (rate ``k A``) rejecting ``B``, fed ``A_in`` and
    ``B_in``. At steady state ``A = Q A_in / (Q + k V)`` and the solids balance
    ``Q B_in + k A V = D B`` with ``D = Q_w + (Q - Q_w)(1 - r)`` give ``B = S / D``
    (``S = Q B_in + k A V``), ``dB/dQ_w = -S r / D**2`` and
    ``dB/dr = S (Q - Q_w) / D**2``."""
    plant = _mbr(simple_model, fouling_rate=0.0, fouling_relax=0.1)
    r, q_w = 0.999, 2.0
    a = Q * A_IN / (Q + K * V)
    d = q_w + (Q - q_w) * (1 - r)
    supply = Q * B_IN + K * a * V
    params = plant.default_parameters()
    state = plant.steady_state(params, tol=1e-12).state

    def b(y):
        return plant.states_by_unit(y)["mbr"][1]

    assert float(b(state)) == pytest.approx(supply / d, rel=1e-8)
    s = plant.steady_state_sensitivity(
        params, state=state, output_fn=b, wrt=["mbr.waste_flow", "mbr.rejection"]
    )
    expected = [[-supply * r / d**2, supply * (Q - q_w) / d**2]]
    np.testing.assert_allclose(np.asarray(s), expected, rtol=1e-7)


def test_the_do_setpoint_moves_the_controlled_concentration_one_for_one(simple_model):
    """With integral action the PI loop holds the sensed ``A`` at its setpoint,
    so ``dA/d(setpoint) = 1`` at the steady state."""
    plant = _do_loop(simple_model, do_setpoint=2.0)
    params = plant.parameter_values({"tank_aeration.setpoint": 2.5})
    state = plant.steady_state(params, tol=1e-12).state

    def a(y):
        return plant.states_by_unit(y)["tank"][0]

    assert float(a(state)) == pytest.approx(2.5, rel=1e-8)
    s = plant.steady_state_sensitivity(
        params, state=state, output_fn=a, wrt=["tank_aeration.setpoint"]
    )
    np.testing.assert_allclose(np.asarray(s), [[1.0]], rtol=1e-7)


def test_a_fixed_dose_flow_sets_the_steady_tank_by_its_closed_form(simple_model):
    """``q`` of reagent ``A = 5`` dosed into the feed: at steady state
    ``A = (Q A_in + 5 q) / (Q + q + k V)``, whose derivative by ``q`` is
    ``(5 (Q + k V) - Q A_in) / (Q + q + k V)**2``."""
    plant = _fixed_dose(simple_model, flow=0.5)
    q, c_r = 0.8, 5.0
    params = plant.parameter_values({"dose.flow": q})
    state = plant.steady_state(params, tol=1e-12).state

    def a(y):
        return plant.states_by_unit(y)["tank"][0]

    assert float(a(state)) == pytest.approx((Q * A_IN + c_r * q) / (Q + q + K * V), rel=1e-8)
    s = plant.steady_state_sensitivity(params, state=state, output_fn=a, wrt=["dose.flow"])
    expected = (c_r * (Q + K * V) - Q * A_IN) / (Q + q + K * V) ** 2
    np.testing.assert_allclose(np.asarray(s), [[expected]], rtol=1e-7)


# --- reports read the parameters the run used ---------------------------------


def test_mbr_tmp_uses_the_membrane_area_parameter(simple_model):
    """``tmp`` at a parameter vector equals ``tmp`` of the unit rebuilt with that
    area: ``tmp_viscosity * (Q / area) * (R_m + R_f)``."""
    plant = _mbr(simple_model)
    unit = plant.units["mbr"]
    plant.check()
    params = plant._params_for_unit("mbr", plant.parameter_values({"mbr.membrane_area": 8.0}))
    got = float(unit.tmp(jnp.asarray(0.3), jnp.asarray(4.0), params))
    assert got == pytest.approx(1.0 * (4.0 / 8.0) * (1.0 + 0.3), rel=1e-12)
    assert float(unit.tmp(jnp.asarray(0.3), jnp.asarray(4.0))) == pytest.approx(
        (4.0 / 5.0) * 1.3, rel=1e-12
    )


def test_the_dose_flow_series_reads_the_dose_parameter(simple_model):
    plant = _fixed_dose(simple_model, flow=0.5)
    sol = plant.solve((0.0, 1.0), t_eval=jnp.asarray([0.0, 1.0]))
    params = plant.parameter_values({"dose.flow": 0.8})
    series = dose_flow_series(plant, "dose", sol.t, sol, params)
    np.testing.assert_array_equal(series, [0.8, 0.8])


def test_digester_gas_reads_the_outflow_coefficient_parameter(plantwide_core):
    """The reported biogas of a run at ``k_p`` equals that of the digester built
    with that ``k_p``, from the same states."""
    plant, rebuilt = _digester(plantwide_core), _digester(plantwide_core, k_p=3.0e4)
    y0 = _digester_state(plant)
    sol = plant.solve((0.0, 0.01), y0=y0, t_eval=jnp.asarray([0.0, 0.01]))
    got = plant.digester_gas(sol, plant.parameter_values({"dig.k_p": 3.0e4}))
    want = rebuilt.digester_gas(sol)
    np.testing.assert_allclose(np.asarray(got.Q), np.asarray(want.Q), rtol=1e-12)
    assert float(got.Q[0]) != pytest.approx(float(plant.digester_gas(sol).Q[0]), rel=1e-3)


def test_storage_report_reads_the_feed_flow_parameter(make_small_sbr_plant):
    """The holding volume's draw in a fill phase is the ``feed_flow`` parameter
    while the volume is above its band."""
    plant = make_small_sbr_plant(feed="storage")
    sol = plant.solve((0.0, 2.0), t_eval=jnp.asarray([0.5, 1.0]))
    report = storage_report(plant, sol, "sbr", plant.parameter_values({"sbr.feed_flow": 12.0}))
    np.testing.assert_allclose(report.draw, [12.0, 12.0], rtol=1e-12)


# --- the parameter layout read before a solve is the solve's -------------------


def test_parameter_order_is_the_same_before_and_after_the_first_solve(simple_model):
    """A plant added out of evaluation order (the splitter before the tank that
    feeds it) numbers its parameters as its solve will: the tank's block, then
    the splitter's, whether read before or after the solve."""
    from aquakin.plant.mixer import SetpointSplitter

    plant = Plant("p", time_unit="s")
    plant.add_unit(
        SetpointSplitter(
            name="split", model=simple_model, output_port_flows={"r": 3.0}, remainder_port="out"
        )
    )
    plant.add_unit(_tank(simple_model, Aeration(species="A", kla=0.3, do_sat=4.0)))
    plant.connect("tank.out", "split.in")
    plant.add_influent("feed", constant_feed(simple_model), to="tank.inlet")
    before = (plant.parameter_names(), np.asarray(plant.default_parameters()))
    plant.solve((0.0, 1.0))
    assert before[0] == plant.parameter_names() == ["simple_decay.A_to_B.k", "tank.kla", "split.r"]
    np.testing.assert_array_equal(before[1], plant.default_parameters())


def test_a_derived_controllers_setpoint_is_a_parameter_before_any_solve(simple_model):
    """The DO controller an ``Aeration(do_setpoint=...)`` implies is derived when
    the parameters are first read, so its setpoint can be set before solving."""
    plant = _do_loop(simple_model, do_setpoint=2.0)
    params = plant.parameter_values({"tank_aeration.setpoint": 2.5})
    assert float(params[plant.parameter_index("tank_aeration.setpoint")]) == 2.5
    assert plant.parameter_names()[-1] == "tank_aeration.setpoint"


def test_dynamic_sensitivity_to_a_fraction_in_a_recycle_loop_matches_a_finite_difference(
    simple_model,
):
    """``Plant.solve_sensitivity`` along a primary clarifier's sludge fraction
    ``f_PS``, whose underflow is recycled to the first of two tanks, against a
    central difference of two solves (step 1e-5; both solves at ``rtol=1e-10``,
    so the difference is good to about 1e-5 relative)."""
    from aquakin.plant import PrimaryClarifier

    plant = Plant("loop", time_unit="s")
    plant.add_unit(
        CSTRUnit(
            name="tank",
            model=simple_model,
            volume=100.0,
            input_port_names=["inlet", "rec"],
            conditions=T_REF,
        )
    )
    plant.add_unit(
        CSTRUnit(
            name="tank2",
            model=simple_model,
            volume=50.0,
            input_port_names=["in"],
            conditions=T_REF,
        )
    )
    plant.add_unit(
        PrimaryClarifier(
            name="primary", model=simple_model, volume=20.0, f_PS=0.3, settling_species=("B",)
        )
    )
    plant.connect("tank.out", "tank2.in")
    plant.connect("tank2.out", "primary.inlet")
    plant.connect("primary.underflow", "tank.rec")
    plant.add_influent("feed", constant_feed(simple_model), to="tank.inlet")
    p0 = plant.default_parameters()
    y0 = plant.initial_state().at[0].set(0.2)
    t_eval = jnp.linspace(0.0, 20.0, 5)
    i, h = plant.parameter_index("primary.f_PS"), 1e-5

    def a2(p):
        sol = plant.solve((0.0, 20.0), params=p, y0=y0, t_eval=t_eval, rtol=1e-10, atol=1e-12)
        return np.asarray(sol.C_named("tank2", "A"))

    fd = (a2(p0.at[i].add(h)) - a2(p0.at[i].add(-h))) / (2 * h)
    _, _, S = plant.solve_sensitivity(
        p0, wrt=["primary.f_PS"], t_span=(0.0, 20.0), t_eval=t_eval, y0=y0, rtol=1e-10
    )[:3]
    got = np.asarray(S[:, plant.states_by_unit(jnp.arange(y0.shape[0]))["tank2"][0], 0])
    assert np.max(np.abs(fd)) > 0.05
    np.testing.assert_allclose(got, fd, rtol=1e-5, atol=1e-8)
