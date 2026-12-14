"""Focused tests for the assembly / argument-validation ``raise`` statements in
``aquakin/plant/plant.py``.

Every test triggers its raise at assembly or argument-check time, before any
stiff plant integration -- so the whole module stays fast. Where a guard is a
defensive check on an internal value that the public ``solve``/``connect`` API
cannot actually produce (an internal gradient-string, the stable-adjoint entry
point), the private method is exercised directly with the offending value; that
is the only way to reach the guard and is noted in the test.

The tiny-plant idioms (a single CSTR + influent, a mixer/tank/splitter loop)
mirror ``tests/integration/test_plant_assembly.py``.
"""

import jax.numpy as jnp
import pytest

import aquakin
from aquakin import IntegratorConfig
from aquakin.plant import CSTRUnit, MixerUnit, Plant
from aquakin.plant.errors import NoModelError
from aquakin.plant.units import stream_model
from tests.helpers import constant_feed


def _single_cstr_plant(net):
    plant = Plant("one", time_unit="s")
    plant.add_unit(
        CSTRUnit(
            name="tank",
            model=net,
            volume=100.0,
            input_port_names=["inlet"],
            conditions={"T": 293.15},
        )
    )
    plant.add_influent("feed", constant_feed(net), to="tank.inlet")
    return plant


# ----- constructor / assembly validation -----------------------------------


def test_recycle_passes_must_be_positive():
    """plant.py:204 -- Plant(recycle_passes=0) is rejected."""
    with pytest.raises(ValueError, match="recycle_passes must be >= 1"):
        Plant("bad", time_unit="d", recycle_passes=0)


def test_add_unit_rejects_duplicate_name(simple_model):
    """plant.py:325 -- re-adding a unit under an existing name is rejected."""
    plant = Plant("dup", time_unit="s")
    plant.add_unit(
        CSTRUnit(
            name="tank",
            model=simple_model,
            volume=100.0,
            input_port_names=["inlet"],
            conditions={"T": 293.15},
        )
    )
    with pytest.raises(ValueError, match="already added"):
        plant.add_unit(
            CSTRUnit(
                name="tank",
                model=simple_model,
                volume=50.0,
                input_port_names=["inlet"],
                conditions={"T": 293.15},
            )
        )


def test_add_influent_rejects_duplicate_name(simple_model):
    """plant.py:365 -- re-registering an influent under an existing name is
    rejected."""
    plant = _single_cstr_plant(simple_model)  # already has "feed"
    with pytest.raises(ValueError, match="Influent 'feed' already added"):
        plant.add_influent("feed", constant_feed(simple_model), to="tank.inlet")


def test_connect_unknown_unit(simple_model):
    """plant.py:597 -- an endpoint naming a unit the plant does not have."""
    plant = _single_cstr_plant(simple_model)
    with pytest.raises(KeyError, match="Unknown unit 'ghost'"):
        plant.connect("ghost", "tank")


def test_unit_model_requires_model_attribute(simple_model):
    """plant.py:719 -- the translator-default helper needs the unit to carry a
    ``model``; a unit without one is a KeyError. No shipped unit lacks a model,
    so the guard is exercised directly with a stand-in object placed in the
    unit table (the only way to reach it)."""
    plant = _single_cstr_plant(simple_model)
    plant.units["modelless"] = object()  # has no .model attribute
    with pytest.raises(KeyError, match="has no 'model' attribute"):
        plant._unit_model("modelless")


def test_a_unit_with_an_outlet_but_no_model_is_named_when_its_model_is_needed(simple_model):
    """A unit whose ``model`` is None (as a controller sensing nothing has)
    wired as a stream source: connecting it needs its model for the translator
    default, and the error names the unit and the need, a ``NoModelError``
    (a ``KeyError``), rather than failing on ``None``."""
    plant = _single_cstr_plant(simple_model)
    mix = MixerUnit(name="mix", model=simple_model, input_port_names=["in"])
    mix.model = None
    plant.add_unit(mix)
    with pytest.raises(
        NoModelError,
        match=r"Unit 'mix' handles no stream \(it has no 'model' attribute, or it is None\), "
        r"so it cannot infer a translator default",
    ):
        plant.connect("mix.out", "tank.inlet")
    assert issubclass(NoModelError, KeyError)


def test_stream_model_returns_the_model_a_unit_carries(simple_model):
    mix = MixerUnit(name="mix", model=simple_model, input_port_names=["in"])
    assert stream_model(mix, "mix", "be read") is simple_model


# ----- aeration / dosing controller materialization ------------------------


def test_aeration_controller_senses_non_concentration_unit():
    """plant.py:794 -- a closed-loop DO controller whose ``sensor`` is a mixer
    (no concentration state) is rejected at topology setup."""
    from aquakin.plant.cstr import Aeration

    asm1 = aquakin.load_model("asm1")
    plant = Plant("bad_aer", time_unit="d")
    plant.add_unit(MixerUnit(name="mix", input_port_names=["a"], model=asm1))
    plant.add_unit(
        CSTRUnit(
            name="reactor",
            model=asm1,
            volume=1000.0,
            input_port_names=["inlet"],
            conditions={"T": 293.15},
            aeration=Aeration(do_setpoint=2.0, sensor="mix"),
        )
    )
    with pytest.raises(ValueError, match="concentrations from its own state: they follow its feed"):
        plant._build_state_layout()  # runs _materialize_aeration


def test_dosing_controller_senses_unknown_unit():
    """plant.py:887 -- a feedback DosingUnit whose ``sensor`` is not a unit of
    the plant is rejected at topology setup."""
    from aquakin.plant.dosing import DosingUnit, Reagent

    asm1 = aquakin.load_model("asm1")
    plant = Plant("bad_dose", time_unit="d")
    plant.add_unit(
        CSTRUnit(
            name="reactor",
            model=asm1,
            volume=1000.0,
            input_port_names=["inlet"],
            conditions={"T": 293.15},
        )
    )
    plant.add_unit(
        DosingUnit(
            name="dose",
            reagent=Reagent.from_species(asm1, SS=4.0e5),
            setpoint=1.0,
            measured_species="SNO",
            sensor="ghost",  # not a unit of the plant
        )
    )
    with pytest.raises(ValueError, match="senses unit 'ghost', which"):
        plant._build_state_layout()  # runs _materialize_dosing


# ----- parameter coercion --------------------------------------------------


def test_coerce_params_wrong_shape(simple_model):
    """plant.py:1140 -- a parameter vector of the wrong length is rejected
    (reached through ``solve(params=...)`` before any integration)."""
    plant = _single_cstr_plant(simple_model)
    bad = jnp.zeros(999)
    with pytest.raises(ValueError, match="params has shape"):
        plant.solve(t_span=(0.0, 1.0), t_eval=jnp.asarray([0.0, 1.0]), params=bad)


# ----- solve argument checks (fire before any real solve) ------------------


def test_solve_y0_wrong_shape(simple_model):
    """plant.py:2431 -- a warm-start ``y0`` of the wrong length is rejected up
    front (the shape check fires before the integration)."""
    plant = _single_cstr_plant(simple_model)
    with pytest.raises(ValueError, match="y0 has shape"):
        plant.solve(t_span=(0.0, 1.0), t_eval=jnp.asarray([0.0, 1.0]), y0=jnp.zeros(999))


@pytest.mark.parametrize("bad", [jnp.nan, jnp.inf])
def test_solve_and_steady_state_refuse_a_non_finite_y0_naming_the_entry(simple_model, bad):
    """A NaN or infinite warm start ran into the step budget and was reported
    as a stiff transient (#1371); it is refused as the reactors refuse one, by
    the unit and state it sits in, before any integration."""
    plant = _single_cstr_plant(simple_model)
    y0 = plant.initial_state().at[1].set(bad)
    match = rf"y0 must be finite; got tank\.B={float(bad)}\."
    with pytest.raises(ValueError, match=match):
        plant.solve(t_span=(0.0, 1.0), y0=y0)
    with pytest.raises(ValueError, match=match):
        plant.steady_state(y0=y0)


def test_solve_and_steady_state_refuse_a_non_finite_parameter_naming_it(simple_model):
    """A NaN rate constant is refused by its ``"<model>.<param>"`` name (#1371)."""
    plant = _single_cstr_plant(simple_model)
    k = plant.parameter_index(f"{simple_model.name}.A_to_B.k")
    params = plant.default_parameters().at[k].set(jnp.nan)
    match = rf"params must be finite; got {simple_model.name}\.A_to_B\.k=nan\."
    with pytest.raises(ValueError, match=match):
        plant.solve(t_span=(0.0, 1.0), params=params)
    with pytest.raises(ValueError, match=match):
        plant.steady_state(params)


@pytest.mark.parametrize("rtol", [2.0, 1.0, -1e-6, float("nan")])
def test_solve_refuses_an_rtol_no_solve_can_meet(simple_model, rtol):
    """``rtol`` was never checked by the plant: 2 or -1 solved without a word,
    and NaN exhausted the step budget (#1371). It is held to the reactors'
    range, finite, ``>= 0`` and below 1."""
    plant = _single_cstr_plant(simple_model)
    with pytest.raises(ValueError, match=r"rtol must be finite, >= 0 and < 1"):
        plant.solve(t_span=(0.0, 1.0), rtol=rtol)


def test_solve_refuses_rtol_and_atol_both_zero(simple_model):
    """No step can meet a zero ``rtol`` with a zero ``atol``; the reactors'
    check says so, and the plant now runs it (#1371)."""
    plant = _single_cstr_plant(simple_model)
    with pytest.raises(ValueError, match=r"rtol and atol are both zero"):
        plant.solve(t_span=(0.0, 1.0), rtol=0.0, atol=0.0)


def test_solve_tspan_end_must_exceed_start(simple_model):
    """plant.py:2444 -- a non-increasing ``t_span`` is rejected before solving."""
    plant = _single_cstr_plant(simple_model)
    with pytest.raises(ValueError, match="t_span end must exceed start"):
        plant.solve(t_span=(5.0, 5.0), t_eval=jnp.asarray([5.0]))


def test_solve_rejects_bad_colored_jacobian(simple_model):
    """plant.py:2645 -- an out-of-range ``colored_jacobian`` is rejected."""
    plant = _single_cstr_plant(simple_model)
    with pytest.raises(ValueError, match="colored_jacobian must be True, False"):
        plant.solve(
            t_span=(0.0, 1.0),
            t_eval=jnp.asarray([0.0, 1.0]),
            integrator=IntegratorConfig(colored_jacobian="bogus"),
        )


def test_solve_rejects_events_and_event_together(simple_model):
    """plant.py:2664 -- passing both the user-facing ``events=`` and the
    low-level ``event=`` is rejected (a non-empty ``events`` list and any
    ``event`` object suffice; the check fires before either is used)."""
    plant = _single_cstr_plant(simple_model)
    sentinel_event = object()
    with pytest.raises(ValueError, match=r"pass either events= .* or"):
        plant.solve(
            t_span=(0.0, 1.0),
            t_eval=jnp.asarray([0.0, 1.0]),
            events=[object()],
            event=sentinel_event,
        )


def test_validate_solve_args_rejects_unknown_gradient(simple_model):
    """plant.py:2641 -- a defensive guard on the internal gradient string. The
    public ``diff=`` decode only ever yields 'auto'/'jax_adjoint', so the guard
    is exercised directly with an out-of-range value."""
    plant = _single_cstr_plant(simple_model)
    with pytest.raises(ValueError, match="gradient must be 'auto'"):
        plant._validate_solve_args(
            events=None,
            event=None,
            integrator=IntegratorConfig(),
            forward_fast=False,
            gradient="nonsense",
            params=plant.default_parameters(),
            y0=None,
        )


def test_validate_solve_args_forward_fast_rejects_stable_adjoint(simple_model):
    """plant.py:2694 -- forward_fast is incompatible with the stable adjoint.
    The ``gradient`` string reaching the validator is 'auto'/'jax_adjoint' from
    the public decode, so this guard on the literal 'stable_adjoint' is
    exercised directly."""
    plant = _single_cstr_plant(simple_model)
    with pytest.raises(ValueError, match="forward_fast is a non-differentiable"):
        plant._validate_solve_args(
            events=None,
            event=None,
            integrator=IntegratorConfig(),
            forward_fast=True,
            gradient="stable_adjoint",
            params=plant.default_parameters(),
            y0=None,
        )


def test_solve_stable_method_rejects_dtmax(simple_model):
    """The default ``diff`` (reverse + stable) forms its own cap-free discrete
    adjoint, so an ``IntegratorConfig(dtmax=...)`` cap alongside it is a usage
    error rather than a silent switch to the through-solve path."""
    plant = _single_cstr_plant(simple_model)
    with pytest.raises(ValueError, match="forms its own discrete adjoint"):
        plant.solve(
            t_span=(0.0, 1.0),
            t_eval=jnp.asarray([0.0, 1.0]),
            integrator=IntegratorConfig(dtmax=0.5),
        )


def test_solve_forward_fast_rejects_events(simple_model):
    """``forward_fast`` runs its own integrator, so it cannot take the
    located-event solve's ``events=``."""
    plant = _single_cstr_plant(simple_model)
    with pytest.raises(ValueError, match="forward_fast is not supported with events="):
        plant.solve(
            t_span=(0.0, 1.0),
            t_eval=jnp.asarray([0.0, 1.0]),
            events=[aquakin.Event(at_times=[0.5], name="noop")],
            forward_fast=True,
        )


def _stable_adjoint_kwargs(**overrides):
    """The full keyword set ``_solve_stable_adjoint`` requires, with valid
    defaults; the guard under test fires before any of them is used."""
    kw = dict(
        rtol=1e-6,
        atol=1e-6,
        solver=None,
        factormax=None,
        colored_jacobian="auto",
        order=5,
        adjoint=None,
        dtmax=None,
        event=None,
        adjoint_max_steps=4096,
        adjoint_low_memory=False,
        time_factor=1.0,
        time_unit=None,
    )
    kw.update(overrides)
    return kw


def test_solve_stable_adjoint_rejects_adjoint_and_dtmax(simple_model):
    """plant.py:2812 -- the stable-adjoint entry point forms its own adjoint and
    controls its own steps, so an explicit adjoint=/dtmax= is rejected. Through
    ``solve`` a non-None dtmax pins the jax_adjoint path, so the guard is
    exercised directly on the private entry point."""
    plant = _single_cstr_plant(simple_model)
    with pytest.raises(ValueError, match="do not also pass adjoint= or dtmax="):
        plant._solve_stable_adjoint(
            0.0,
            1.0,
            jnp.asarray([0.0, 1.0]),
            plant.default_parameters(),
            plant.initial_state(),
            **_stable_adjoint_kwargs(dtmax=0.5),  # not allowed on this path
        )


def test_solve_stable_adjoint_rejects_event(simple_model):
    """plant.py:2817 -- an ``event=`` is only supported on the forward
    jax_adjoint path, so the stable-adjoint entry point rejects it. Exercised
    directly (through ``solve`` an ``event`` pins jax_adjoint)."""
    plant = _single_cstr_plant(simple_model)
    with pytest.raises(ValueError, match="only supported on the forward"):
        plant._solve_stable_adjoint(
            0.0,
            1.0,
            jnp.asarray([0.0, 1.0]),
            plant.default_parameters(),
            plant.initial_state(),
            **_stable_adjoint_kwargs(event=object()),
        )


# ----- operating-condition sensitivity spec validation ---------------------


def test_parse_operating_unknown_species(simple_model):
    """plant.py:4104 -- an ``influent_concentration`` operating spec naming a
    species not in the influent model is rejected. Pure spec validation (the
    sensitivity entry points call it before any solve), exercised directly."""
    plant = _single_cstr_plant(simple_model)
    with pytest.raises(KeyError, match="operating species 'ZZ' is not in"):
        plant._parse_operating(
            [{"kind": "influent_concentration", "port": "feed", "species": "ZZ"}]
        )


# ----- a non-finite start into the sensitivity and analysis entry points ----


def _non_finite_start(plant, model):
    """A ``y0`` with ``tank.B = nan``, a ``params`` with the rate constant
    ``nan``, the rate constant's name and the two messages that refuse them."""
    name = f"{model.name}.A_to_B.k"
    y0 = plant.initial_state().at[1].set(jnp.nan)
    params = plant.default_parameters().at[plant.parameter_index(name)].set(jnp.nan)
    return y0, params, name, r"y0 must be finite; got tank\.B=nan\.", rf"params must be finite; got {name}=nan\."


def test_solve_sensitivity_refuses_a_non_finite_start_naming_the_entry(simple_model):
    """A NaN start ran the forward sensitivity solve into its minimum step
    (#1391); it is refused by name, as ``solve`` refuses it."""
    plant = _single_cstr_plant(simple_model)
    y0, params, name, y0_match, params_match = _non_finite_start(plant, simple_model)
    with pytest.raises(ValueError, match=y0_match):
        plant.solve_sensitivity(None, [name], t_span=(0.0, 1.0), y0=y0)
    with pytest.raises(ValueError, match=params_match):
        plant.solve_sensitivity(params, [name], t_span=(0.0, 1.0))


@pytest.mark.parametrize("mode", ["reverse", "forward"])
def test_dynamic_sensitivity_refuses_a_non_finite_start_in_either_mode(simple_model, mode):
    """Reverse mode solves under ``jax.jit``, where ``solve`` cannot check the
    traced start, and forward mode runs ``solve_sensitivity``; both refused
    nothing before (#1391)."""
    plant = _single_cstr_plant(simple_model)
    y0, params, name, y0_match, params_match = _non_finite_start(plant, simple_model)
    kw = dict(output_fn=lambda sol: sol.state[-1], t_span=(0.0, 1.0), wrt=[name], mode=mode)
    with pytest.raises(ValueError, match=y0_match):
        plant.dynamic_sensitivity(y0=y0, **kw)
    with pytest.raises(ValueError, match=params_match):
        plant.dynamic_sensitivity(params, **kw)


def test_dynamic_dgsm_refuses_a_non_finite_y0(simple_model):
    """The reverse screen's jitted solve cannot check a traced start (#1391)."""
    plant = _single_cstr_plant(simple_model)
    y0, _, name, y0_match, _ = _non_finite_start(plant, simple_model)
    with pytest.raises(ValueError, match=y0_match):
        plant.dynamic_dgsm(
            jnp.asarray([[0.5, 2.0]]),
            output_fn=lambda sol: sol.state[-1],
            t_span=(0.0, 1.0),
            wrt=[name],
            y0=y0,
            n_samples=2,
        )


def test_calibrate_refuses_a_non_finite_start_naming_the_entry(simple_model):
    """A NaN ``y0`` met a tracer error and a NaN ``params`` a failed starting
    solve (#1391); both are refused by name before the fit starts."""
    plant = _single_cstr_plant(simple_model)
    y0, params, name, y0_match, params_match = _non_finite_start(plant, simple_model)
    kw = dict(target="tank.out", observed_channels=["A"])
    obs, t_obs = jnp.ones((2, 1)), jnp.asarray([0.5, 1.0])
    with pytest.raises(ValueError, match=y0_match):
        plant.calibrate(obs, t_obs, [name], y0=y0, **kw)
    with pytest.raises(ValueError, match=params_match):
        plant.calibrate(obs, t_obs, [name], params=params, **kw)


def test_forward_fisher_information_refuses_a_non_finite_start(simple_model):
    """The forward Fisher information (and the sensor ranking, which shares
    its design) takes ``S`` from ``solve_sensitivity`` and so ran into its
    minimum step on a NaN start (#1391)."""
    from aquakin.plant import (
        PlantObservable,
        SensorSet,
        plant_fisher_information,
        plant_rank_sensor_sets,
    )

    plant = _single_cstr_plant(simple_model)
    y0, params, name, y0_match, params_match = _non_finite_start(plant, simple_model)
    observable = PlantObservable("tank.out", ["A"])
    t_obs = jnp.asarray([0.5, 1.0])
    with pytest.raises(ValueError, match=y0_match):
        plant_fisher_information(plant, [observable], t_obs, [name], sigma=1.0, y0=y0)
    with pytest.raises(ValueError, match=params_match):
        plant_rank_sensor_sets(
            plant, [SensorSet([observable], sigma=1.0)], t_obs, [name], params=params
        )


def test_steady_state_sensitivity_at_a_given_state_refuses_a_non_finite_start(simple_model):
    """At a given ``state`` no solve runs to refuse a NaN, so the IFT returned
    NaN sensitivities silently (#1407); a NaN in ``state`` (named as such) or
    in ``params`` is refused by name, as ``steady_state`` refuses them."""
    plant = _single_cstr_plant(simple_model)
    y0, params, name, _, params_match = _non_finite_start(plant, simple_model)
    with pytest.raises(ValueError, match=r"state must be finite; got tank\.B=nan\."):
        plant.steady_state_sensitivity(state=y0, wrt=[name])
    with pytest.raises(ValueError, match=params_match):
        plant.steady_state_sensitivity(params, state=plant.initial_state(), wrt=[name])
