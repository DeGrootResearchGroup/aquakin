"""Plant calibration through the forward-model seam (``plant.calibrate``).

The reactor-calibration machinery is reused unchanged for a plant: only the
forward solve (``plant.solve`` + stream reconstruction) and the by-name plant
parameter surface differ. These tests pin the plant end on a small, non-stiff
single-CSTR plant -- a synthetic-data parameter recovery (with the reverse
stable-adjoint gradient flowing through the whole plant solve) and the
plant-specific validation errors.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import FreeICConfig, OptimizerConfig
from aquakin.integrate._solver import StepBudgetError
from aquakin.integrate.calibration.config import _SweepPoint
from aquakin.plant import CSTRUnit, Plant
from aquakin.plant.influent import InfluentSeries
from tests.conftest import FIXTURES
from tests.helpers import gauss_newton_through_solve_fit, single_cstr_plant


def _two_cstr_plant(net):
    """A two-unit chain (tank1 -> tank2) on the same decay model, constant feed.

    Both tanks reference the same model, so the plant has one shared parameter
    block (``"simple_decay.A_to_B.k"``) and two output streams (``"tank1"`` /
    ``"tank2"``) -- a small vehicle for a multi-stream fit."""
    plant = Plant("two_cstr", time_unit="s")
    for name in ("tank1", "tank2"):
        plant.add_unit(
            CSTRUnit(
                name=name,
                model=net,
                volume=100.0,
                input_port_names=["inlet"],
                conditions={"T": 293.15},
            )
        )
    plant.connect("tank1", "tank2.inlet")
    influent = InfluentSeries(
        t=jnp.asarray([0.0, 100.0]),
        Q=jnp.asarray([10.0, 10.0]),
        C=jnp.asarray([[1.0, 0.0], [1.0, 0.0]]),
        model=net,
    )
    plant.add_influent("feed", influent, to="tank1.inlet")
    return plant


@pytest.fixture(scope="module")
def decay_plant(simple_model):
    """The single-CSTR plant on the session decay model, shared by the module: no
    test mutates it, so its compiled solves are reused across the fits."""
    return simple_model, single_cstr_plant(simple_model)


@pytest.fixture
def two_tank_plant(simple_model):
    """A fresh two-tank plant per test (one test adds a unit to it)."""
    return simple_model, _two_cstr_plant(simple_model)


PARAM = "simple_decay.A_to_B.k"


@pytest.mark.slow  # a plant solve inside an optimizer loop
def test_plant_calibrate_recovers_synthetic_parameter(decay_plant):
    """Generate synthetic effluent B(t) at a known rate constant, then recover it
    from a perturbed start by fitting the plant parameter against the stream."""
    net, plant = decay_plant
    base = plant.default_parameters()
    gidx = plant.parameter_index(PARAM)
    true_k = float(base[gidx])

    t_obs = jnp.linspace(1.0, 40.0, 8)
    truth_params = base.at[gidx].set(true_k)
    sol = plant.solve(t_span=(0.0, 40.0), t_eval=t_obs, params=truth_params)
    obs_B = plant.stream(sol, "tank", truth_params).C_named("B")  # (n_t,)

    # Start well away from the truth; recover it.
    start = base.at[gidx].set(true_k * 0.3)
    result = plant.calibrate(
        obs_B,
        t_obs,
        [PARAM],
        target="tank",
        observed_channels=["B"],
        params=start,
        transforms={PARAM: "positive_log"},
        optimizer=OptimizerConfig(max_iter=60),
    )
    assert result.converged
    # The fit's default window starts at 0, where the data's solve started, so
    # the loss minimum is at true_k up to the optimizer's tolerance -- the fit
    # finding it confirms the gradient flows correctly through the whole plant.
    assert result.params_named[PARAM] == pytest.approx(true_k, rel=1e-3)
    # The fitted full vector carries the recovered value at the right slot.
    assert float(result.params[gidx]) == pytest.approx(true_k, rel=1e-3)


def test_plant_calibrate_gradient_matches_fd_through_the_plant(decay_plant, monkeypatch):
    """The objective gradient a plant fit hands the optimizer -- the reverse
    stable adjoint through the whole plant solve -- equals a central finite
    difference of the same objective, and check_finite=True passes. The
    objective is captured from the multistart runner (which then runs as usual)
    and evaluated at half the true rate, away from the optimum. The step is
    1e-4 in log k, whose truncation error is far below ``rel=1e-6``."""
    import aquakin.plant.calibrate as plant_cal

    net, plant = decay_plant
    base = plant.default_parameters()
    gidx = plant.parameter_index(PARAM)
    t_obs = jnp.linspace(1.0, 20.0, 5)
    sol = plant.solve(t_span=(0.0, 20.0), t_eval=t_obs, params=base)
    obs_B = plant.stream(sol, "tank", base).C_named("B")
    seen = {}
    real = plant_cal._run_multistart

    def capture(cfg, bundle, theta0, opt_bounds, starts=None, **kw):
        seen["bundle"] = bundle
        return real(cfg, bundle, theta0, opt_bounds, starts=starts, **kw)

    monkeypatch.setattr(plant_cal, "_run_multistart", capture)
    # A single L-BFGS-B step from the truth; check_finite would raise on a NaN.
    result = plant.calibrate(
        obs_B,
        t_obs,
        [PARAM],
        target="tank",
        observed_channels=["B"],
        params=base,
        transforms={PARAM: "positive_log"},
        optimizer=OptimizerConfig(max_iter=1),
        check_finite=True,
    )
    assert np.isfinite(result.loss)

    value_and_grad = seen["bundle"].value_and_grad
    x = jnp.asarray([np.log(0.5 * float(base[gidx]))])
    _, g = value_and_grad(x)
    h = 1e-4
    fd = (float(value_and_grad(x + h)[0]) - float(value_and_grad(x - h)[0])) / (2 * h)
    assert fd < 0.0                                   # loss falls toward the true k
    assert float(g[0]) == pytest.approx(fd, rel=1e-6)


def test_plant_calibrate_starts_at_zero_by_default(decay_plant):
    """Data generated from ``t = 0`` and first sampled at ``t = 1`` are matched
    exactly at the true rate with no ``t_span``: the default window starts at 0,
    as for ``aquakin.calibrate``, so ``y0`` is the state at 0 and not restarted
    at the first sample. Starting at the first sample instead leaves a loss of
    1.8e-3 at the truth (a 2.5 % bias in the fitted rate). The bound is the
    agreement of two adaptive solves of the same trajectory: the loss is a mean
    square of differences of order ``rtol`` times B (about 1e-13), measured at
    3e-17."""
    net, plant = decay_plant
    base = plant.default_parameters()
    t_obs = jnp.linspace(1.0, 20.0, 5)
    sol = plant.solve(t_span=(0.0, 20.0), t_eval=t_obs, params=base)
    obs_B = plant.stream(sol, "tank", base).C_named("B")
    result = plant.calibrate(
        obs_B,
        t_obs,
        [PARAM],
        target="tank",
        observed_channels=["B"],
        params=base,
        transforms={PARAM: "positive_log"},
        priors=None,
        optimizer=OptimizerConfig(max_iter=1),
    )
    assert result.loss < 1e-12


def test_plant_fisher_information_starts_at_zero_by_default(decay_plant):
    """The plant Fisher information with no ``t_span`` is the one over
    ``(0, t_obs[-1])``, not over a window starting at the first sample, which
    gives a different matrix (the trajectory restarted from ``y0`` at t = 1)."""
    from aquakin.plant import plant_fisher_information

    net, plant = decay_plant
    t_obs = jnp.linspace(1.0, 20.0, 5)
    kw = {"sigma": 0.1, "transforms": {PARAM: "none"}}
    default = plant_fisher_information(plant, [("tank", ["B"])], t_obs, [PARAM], **kw)
    from_zero = plant_fisher_information(
        plant, [("tank", ["B"])], t_obs, [PARAM], t_span=(0.0, 20.0), **kw
    )
    from_first = plant_fisher_information(
        plant, [("tank", ["B"])], t_obs, [PARAM], t_span=(1.0, 20.0), **kw
    )
    np.testing.assert_allclose(default.matrix, from_zero.matrix, rtol=1e-12)
    assert abs(float(from_first.matrix[0, 0]) / float(default.matrix[0, 0]) - 1.0) > 1e-2


def test_plant_calibrate_leaves_a_declared_prior_out_by_default(decay_with_prior):
    """``Plant.calibrate`` applies no rate prior unless asked, as
    ``aquakin.calibrate``: from the true rate (0.1) on noise-free data, the
    model's declared prior at 0.3 (std 0.003) neither enters the result nor moves
    the fit off the truth. With the prior, the first step leaves it."""
    plant = single_cstr_plant(decay_with_prior)
    param = "decay_with_prior.A_to_B.k"
    base = plant.default_parameters()
    t_obs = jnp.linspace(1.0, 20.0, 5)
    sol = plant.solve(t_span=(0.0, 20.0), t_eval=t_obs, params=base)
    obs_B = plant.stream(sol, "tank", base).C_named("B")
    common = dict(
        target="tank",
        observed_channels=["B"],
        t_span=(0.0, 20.0),
        params=base,
        transforms={param: "positive_log"},
        loss="nll",
        sigma=0.01,
        optimizer=OptimizerConfig(max_iter=1),
    )
    default = plant.calibrate(obs_B, t_obs, [param], **common)
    assert default.priors_applied == {}
    assert default.params_named[param] == pytest.approx(0.1, rel=1e-6)
    with_prior = plant.calibrate(obs_B, t_obs, [param], priors=aquakin.PriorConfig(), **common)
    assert with_prior.priors_applied == {param: (0.3, 0.003)}
    assert with_prior.params_named[param] > 0.1 * (1 + 1e-3)


@pytest.mark.slow  # a full BSM1 fit, about two minutes
def test_plant_calibrate_recovers_a_bsm1_parameter_at_its_benchmark_value():
    """On noise-free BSM1 data made at the benchmark's bH = 0.3, a fit started
    at 0.6 recovers 0.3 with the default priors (none). The asm1 model declares
    bH's prior at its textbook 0.62 with std 0.0124, 26 std away, which used to
    hold the fit near 0.61 even from the truth."""
    from aquakin import load_model
    from aquakin.plant.bsm import bsm1_warm_start, build_bsm1, load_bsm1_influent

    asm1 = load_model("asm1")
    plant = build_bsm1(asm1, use_takacs=False)
    dry = load_bsm1_influent("dry", asm1)
    plant.add_influent(
        "influent",
        InfluentSeries(
            t=jnp.asarray([0.0, 200.0]),
            Q=jnp.asarray([float(dry.Q[0]), float(dry.Q[0])]),
            C=jnp.tile(dry.C[0], (2, 1)),
            model=asm1,
        ),
    )
    y0 = bsm1_warm_start(plant)
    base = plant.default_parameters()
    gidx = plant.parameter_index("asm1.bH")
    assert float(base[gidx]) == pytest.approx(0.3, rel=1e-12)
    t_obs = jnp.linspace(0.5, 8.0, 12)
    sol = plant.solve(t_span=(0.0, 8.0), t_eval=t_obs, params=base, y0=y0)
    eff = plant.stream(sol, "effluent", base)
    obs = jnp.stack([eff.C_named("SNH"), eff.C_named("SNO")], axis=1)
    result = plant.calibrate(
        obs,
        t_obs,
        ["asm1.bH"],
        target="effluent",
        observed_channels=["SNH", "SNO"],
        params=base.at[gidx].set(0.6),
        y0=y0,
        t_span=(0.0, 8.0),
    )
    assert result.priors_applied == {}
    # The data and the fit are two adaptive solves of the plant at its rtol.
    assert result.params_named["asm1.bH"] == pytest.approx(0.3, rel=1e-3)


@pytest.mark.slow  # a plant solve inside an optimizer loop
def test_plant_calibrate_multi_stream_recovers(two_tank_plant):
    """A single shared rate constant recovered from TWO output streams at once
    (the tank1 and tank2 effluents), fit through `observables=`."""
    net, plant = two_tank_plant
    base = plant.default_parameters()
    gidx = plant.parameter_index(PARAM)
    true_k = float(base[gidx])

    t_obs = jnp.linspace(1.0, 40.0, 8)
    truth = base.at[gidx].set(true_k)
    sol = plant.solve(t_span=(0.0, 40.0), t_eval=t_obs, params=truth)
    b1 = plant.stream(sol, "tank1", truth).C_named("B")
    b2 = plant.stream(sol, "tank2", truth).C_named("B")
    obs = jnp.stack([b1, b2], axis=1)  # (n_t, 2): one column per stream

    start = base.at[gidx].set(true_k * 0.3)
    result = plant.calibrate(
        obs,
        t_obs,
        [PARAM],
        observables=[
            aquakin.plant.PlantObservable("tank1", ["B"]),
            aquakin.plant.PlantObservable("tank2", ["B"]),
        ],
        params=start,
        transforms={PARAM: "positive_log"},
        optimizer=OptimizerConfig(max_iter=60),
    )
    assert result.converged
    assert result.params_named[PARAM] == pytest.approx(true_k, rel=5e-2)


def test_plant_observable_normalizer():
    """The observable spec accepts a PlantObservable, a bare stream name, a dict,
    and a (stream, channels) pair; a bad entry is rejected."""
    from aquakin.plant.calibrate import PlantObservable, _normalize_observables

    # Single-target fallback when observables is None.
    assert _normalize_observables(None, "effluent", ["SNH"]) == [
        PlantObservable("effluent", ["SNH"])
    ]
    # Mixed forms all coerce to PlantObservable.
    out = _normalize_observables(
        [
            PlantObservable("a", ("X",)),
            "b",
            {"stream": "c", "channels": ["Y"]},
            ("d", ["Z"]),
        ],
        "unused",
        None,
    )
    assert [o.stream for o in out] == ["a", "b", "c", "d"]
    assert out[1].channels is None  # bare name -> all channels
    with pytest.raises(TypeError, match="each observable must be"):
        _normalize_observables([123], "x", None)


def test_plant_calibrate_multi_stream_shape_mismatch(two_tank_plant):
    """Two observables expect two columns; a 1-column observations array errors
    (fast, before any solve)."""
    net, plant = two_tank_plant
    with pytest.raises(ValueError, match="across the observable"):
        plant.calibrate(
            jnp.zeros((3, 1)),
            jnp.array([1.0, 2.0, 3.0]),
            [PARAM],
            observables=[("tank1", ["B"]), ("tank2", ["B"])],
        )


@pytest.mark.slow  # value and gradient through the full BSM1 solve
def test_plant_calibrate_bsm1_gradient_matches_fd(monkeypatch):
    """The objective gradient of a BSM1 fit -- five aerated reactors, a settler
    and the internal + RAS recycles, from the effluent nitrogen -- matches a
    central finite difference of the same objective, with the reverse stable
    adjoint flowing through the whole stiff monolithic solve. The objective is
    captured from the multistart runner (the fit itself is not run: the
    single-CSTR fits above check the optimizer end) and evaluated at 0.7 muH.

    asm1's declared prior on muH is switched off (``priors=None``): at
    0.7 muH its gradient is about 1000 times the data term's, so with it on the
    comparison would check the prior's closed form, not the adjoint. The step
    is 1e-3 in log muH: steps of 1e-2, 3e-3 and 1e-3 agree with the gradient to
    3.4e-4, 2.9e-5 and 3.8e-6 relative, falling as h^2 (truncation), and steps
    of 3e-4 and below leave it for a plateau about 2.3e-4 away that does not
    move with the step (the solve-tolerance floor: the perturbed solves take a
    different step sequence). 1e-3 is the step nearest the gradient, so
    ``rel=1e-5`` holds with a 2.6x margin."""
    import aquakin.plant.calibrate as plant_cal
    from aquakin import load_model
    from aquakin.plant.bsm import bsm1_warm_start, build_bsm1, load_bsm1_influent

    asm1 = load_model("asm1")
    # The ideal clarifier: the check is of the calibration gradient, and the step
    # study in the docstring was made on this plant.
    plant = build_bsm1(asm1, use_takacs=False)
    # A constant influent (the dry-weather first sample) gives a clean transient.
    dry = load_bsm1_influent("dry", asm1)
    plant.add_influent(
        "influent",
        InfluentSeries(
            t=jnp.asarray([0.0, 200.0]),
            Q=jnp.asarray([float(dry.Q[0]), float(dry.Q[0])]),
            C=jnp.tile(dry.C[0], (2, 1)),
            model=asm1,
        ),
    )
    y0 = bsm1_warm_start(plant)
    gidx = plant.parameter_index("asm1.muH")
    # At the model's own (textbook) parameters, where the step study above was
    # made; build_bsm1's default is the benchmark's set, another operating point.
    own = dict(zip(asm1.parameters, np.asarray(asm1.default_parameters()).tolist(), strict=True))
    base = plant.parameter_values({f"asm1.{name}": value for name, value in own.items()})
    true_muH = float(base[gidx])

    t_obs = jnp.linspace(0.5, 8.0, 6)
    sol = plant.solve(t_span=(0.0, 8.0), t_eval=t_obs, params=base, y0=y0)
    eff = plant.stream(sol, "effluent", base)
    obs = jnp.stack([eff.C_named("SNH"), eff.C_named("SNO")], axis=1)

    seen = {}

    def capture(cfg, bundle, theta0, opt_bounds, starts=None, **kw):
        seen["bundle"] = bundle
        raise _Stop

    monkeypatch.setattr(plant_cal, "_run_multistart", capture)
    with pytest.raises(_Stop):
        plant.calibrate(
            obs,
            t_obs,
            ["asm1.muH"],
            target="effluent",
            observed_channels=["SNH", "SNO"],
            params=base.at[gidx].set(true_muH * 0.7),
            y0=y0,
            # The window the step study above was made on.
            t_span=(0.5, 8.0),
            transforms={"asm1.muH": "positive_log"},
            priors=None,
        )
    value_and_grad = seen["bundle"].value_and_grad
    x = jnp.asarray([np.log(0.7 * true_muH)])
    _, g = value_and_grad(x)
    h = 1e-3
    fd = (float(value_and_grad(x + h)[0]) - float(value_and_grad(x - h)[0])) / (2 * h)
    assert fd < 0.0                                   # loss falls toward the true muH
    assert float(g[0]) == pytest.approx(fd, rel=1e-5)


@pytest.mark.slow  # a plant solve inside an optimizer loop
def test_plant_calibrate_free_ic_recovers(decay_plant):
    """Jointly recover a rate constant AND an assembled-state initial condition
    (the tank's initial A) from the early transient, via `free_ic`."""
    net, plant = decay_plant
    plant._build_state_layout()
    a_idx = plant._state_layout["tank"][0] + net.species_index["A"]
    base = plant.default_parameters()
    true_A0 = 5.0
    true_y0 = plant.initial_state().at[a_idx].set(true_A0)

    # Observe the early transient, where the initial condition still matters
    # (integrate from t=0 so the fitted IC is the t=0 value).
    t_obs = jnp.linspace(0.2, 6.0, 8)
    sol = plant.solve(t_span=(0.0, 6.0), t_eval=t_obs, y0=true_y0)
    obs_A = plant.stream(sol, "tank", None).C_named("A")

    result = plant.calibrate(
        obs_A,
        t_obs,
        [PARAM],
        target="tank",
        observed_channels=["A"],
        params=base,
        y0=plant.initial_state(),  # start from the default (A0 = 1)
        t_span=(0.0, 6.0),
        free_ic=FreeICConfig(["tank.A"]),
        transforms={PARAM: "positive_log"},
        optimizer=OptimizerConfig(max_iter=80),
    )
    assert result.converged
    assert result.params_named[PARAM] == pytest.approx(
        float(base[plant.parameter_index(PARAM)]), rel=5e-2
    )
    assert result.ic_named[0]["tank.A"] == pytest.approx(true_A0, rel=5e-2)
    # The fitted full state carries the recovered IC at its flat slot.
    assert float(result.C0_fitted[0][a_idx]) == pytest.approx(true_A0, rel=5e-2)


def test_plant_free_ic_normalizer():
    """The free-IC spec accepts 'unit.species' strings and (unit, species) pairs;
    a malformed entry is rejected."""
    from aquakin.plant.calibrate import _normalize_free_ic

    assert _normalize_free_ic(["tank.A", ("tank2", "B")]) == [("tank", "A"), ("tank2", "B")]
    assert _normalize_free_ic(None) == []
    with pytest.raises(ValueError, match="must be 'unit"):
        _normalize_free_ic(["no_dot"])
    with pytest.raises(TypeError, match="free_ic entry must be"):
        _normalize_free_ic([123])


def test_each_dataset_hands_the_forward_model_its_c0(decay_plant):
    """The ``C0`` each dataset hands the forward model: its own ``y0`` in a
    multi-batch fit; the base state whose free slot the fit overrides in a
    free-IC fit (the plant's initial state, or the ``y0`` given); and, in a
    plain fit, a placeholder the forward model does not read."""
    from aquakin.plant.calibrate import PlantObservable, _resolve_plant_problem

    net, plant = decay_plant
    obs, t_obs = jnp.array([[0.5], [0.4]]), jnp.array([1.0, 2.0])
    kwargs = dict(
        observables=[PlantObservable("tank", ["A"])],
        t_span=None,
        params=None,
        transforms=None,
        priors=aquakin.PriorConfig(),
        loss="nll",
        sigma=0.1,
        ic_bounds=(1e-3, 1e4),
        ic_prior_log_std=1.0,
    )

    def c0s(observations, times, **kw):
        problem, _, use_c0 = _resolve_plant_problem(plant, observations, times, [PARAM],
                                                    **kwargs, **kw)
        return [np.asarray(c) for c in problem.C0_base], use_c0, problem

    starts = [jnp.array([1.0, 0.0]), jnp.array([0.5, 0.5])]
    C0, use_c0, _ = c0s([obs, obs], [t_obs, t_obs], free_ic=None, y0=starts)
    assert use_c0
    np.testing.assert_array_equal(np.stack(C0), np.stack(starts))

    a = net.species_index["A"]
    for y0, base in ((None, plant.initial_state()), (jnp.array([0.7, 0.3]), [0.7, 0.3])):
        C0, use_c0, problem = c0s(obs, t_obs, free_ic=[("tank", "A")], y0=y0)
        assert use_c0
        np.testing.assert_array_equal(np.stack(C0), np.asarray([base]))
        assert problem.free_ic == ["tank.A"]
        assert np.asarray(problem.ic_species_idx).tolist() == [a]

    C0, use_c0, _ = c0s(obs, t_obs, free_ic=None, y0=None)
    assert not use_c0
    np.testing.assert_array_equal(np.stack(C0), np.zeros((1, 1)))


def test_plant_calibrate_free_ic_unknown_species(decay_plant):
    net, plant = decay_plant
    with pytest.raises(KeyError, match="Unknown free_ic species"):
        plant.calibrate(
            jnp.zeros((3, 1)),
            jnp.array([0.2, 0.4, 0.6]),
            [PARAM],
            target="tank",
            observed_channels=["A"],
            free_ic=FreeICConfig(["tank.Z"]),
        )


def test_plant_calibrate_free_ic_bad_bounds(decay_plant):
    net, plant = decay_plant
    with pytest.raises(ValueError, match="ic_bounds must satisfy"):
        plant.calibrate(
            jnp.zeros((3, 1)),
            jnp.array([0.2, 0.4, 0.6]),
            [PARAM],
            target="tank",
            observed_channels=["A"],
            free_ic=FreeICConfig(["tank.A"], bounds=(5.0, 1.0)),
        )


def test_plant_calibrate_tobs_must_be_ascending(decay_plant):
    net, plant = decay_plant
    with pytest.raises(ValueError, match="strictly ascending"):
        plant.calibrate(
            jnp.zeros((3, 1)),
            jnp.array([1.0, 0.5, 2.0]),
            [PARAM],
            target="tank",
            observed_channels=["A"],
        )


def test_plant_calibrate_transform_initial_value_guards(decay_plant):
    net, plant = decay_plant
    gidx = plant.parameter_index(PARAM)
    base = plant.default_parameters()
    # positive_log requires a positive start value.
    with pytest.raises(ValueError, match="<= 0"):
        plant.calibrate(
            jnp.zeros((3, 1)),
            jnp.array([0.2, 0.4, 0.6]),
            [PARAM],
            target="tank",
            observed_channels=["A"],
            params=base.at[gidx].set(0.0),
            transforms={PARAM: "positive_log"},
        )
    # logit requires a start in (0, 1).
    with pytest.raises(ValueError, match=r"not in \(0, 1\)"):
        plant.calibrate(
            jnp.zeros((3, 1)),
            jnp.array([0.2, 0.4, 0.6]),
            [PARAM],
            target="tank",
            observed_channels=["A"],
            params=base.at[gidx].set(1.5),
            transforms={PARAM: "logit"},
        )


def test_plant_calibrate_unknown_unit_in_target(decay_plant):
    net, plant = decay_plant
    with pytest.raises((KeyError, ValueError), match="Unknown unit"):
        plant.calibrate(
            jnp.zeros((3, 1)),
            jnp.array([0.2, 0.4, 0.6]),
            [PARAM],
            target="nope.outlet",
            observed_channels=["A"],
        )


def test_plant_param_namespace_surface(decay_plant):
    from aquakin.plant.calibrate import _PlantParamNamespace

    net, plant = decay_plant
    ns = _PlantParamNamespace(plant)
    assert ns.parameters == list(plant.parameter_names())
    assert ns.param_index[PARAM] == plant.parameter_index(PARAM)
    assert jnp.allclose(ns.default_parameters(), plant.default_parameters())


@pytest.mark.slow  # two plant solves per objective evaluation
def test_plant_calibrate_multibatch_recovers(decay_plant):
    """Joint multi-batch fit: two runs of the same plant from different initial
    states share one rate constant, and their summed data terms recover it."""
    net, plant = decay_plant
    plant._build_state_layout()
    a_idx = plant._state_layout["tank"][0] + net.species_index["A"]
    base = plant.default_parameters()
    true_k = float(base[plant.parameter_index(PARAM)])
    t_obs = jnp.linspace(0.5, 8.0, 6)

    def _run(a0):
        y0 = plant.initial_state().at[a_idx].set(a0)
        obs = plant.stream(
            plant.solve(t_span=(0.0, 8.0), t_eval=t_obs, y0=y0), "tank", None
        ).C_named("B")
        return obs, y0

    o1, y1 = _run(3.0)
    o2, y2 = _run(8.0)  # a genuinely different transient

    result = plant.calibrate(
        [o1, o2],
        [t_obs, t_obs],
        [PARAM],
        target="tank",
        observed_channels=["B"],
        params=base.at[plant.parameter_index(PARAM)].set(true_k * 0.4),
        y0=[y1, y2],
        t_span=[(0.0, 8.0), (0.0, 8.0)],
        transforms={PARAM: "positive_log"},
        optimizer=OptimizerConfig(max_iter=60),
    )
    assert result.converged
    assert result.params_named[PARAM] == pytest.approx(true_k, rel=5e-2)


def test_plant_calibrate_multibatch_requires_y0_list(decay_plant):
    """A multi-batch fit (list of observation arrays) needs one y0 per dataset."""
    net, plant = decay_plant
    obs = [jnp.zeros((3, 1)), jnp.zeros((3, 1))]
    t = [jnp.array([0.2, 0.4, 0.6]), jnp.array([0.2, 0.4, 0.6])]
    with pytest.raises(ValueError, match="needs y0 as a list"):
        plant.calibrate(obs, t, [PARAM], target="tank", observed_channels=["B"], y0=None)


def test_plant_calibrate_multibatch_rejects_free_ic(decay_plant):
    net, plant = decay_plant
    obs = [jnp.zeros((3, 1)), jnp.zeros((3, 1))]
    t = [jnp.array([0.2, 0.4, 0.6]), jnp.array([0.2, 0.4, 0.6])]
    with pytest.raises(ValueError, match="free_ic is not yet supported"):
        plant.calibrate(
            obs,
            t,
            [PARAM],
            target="tank",
            observed_channels=["B"],
            y0=[plant.initial_state(), plant.initial_state()],
            free_ic=FreeICConfig(["tank.A"]),
        )


def test_plant_calibrate_multibatch_length_mismatch(decay_plant):
    net, plant = decay_plant
    with pytest.raises(ValueError, match="lists of equal length"):
        plant.calibrate(
            [jnp.zeros((3, 1)), jnp.zeros((3, 1))],
            [jnp.array([0.2, 0.4, 0.6])],
            [PARAM],
            target="tank",
            observed_channels=["B"],
            y0=[plant.initial_state(), plant.initial_state()],
        )


# ---------- validation (fast, no solve) ----------


def test_plant_calibrate_rejects_unknown_parameter(decay_plant):
    net, plant = decay_plant
    with pytest.raises(KeyError, match="Unknown plant parameter"):
        plant.calibrate(jnp.zeros(3), jnp.array([1.0, 2.0, 3.0]), ["nope.k"], target="tank")


def test_plant_calibrate_rejects_unknown_target(decay_plant):
    net, plant = decay_plant
    with pytest.raises(KeyError, match="Unknown calibration target"):
        plant.calibrate(jnp.zeros(3), jnp.array([1.0, 2.0, 3.0]), [PARAM], target="not_a_stream")


def test_plant_calibrate_rejects_unknown_channel(decay_plant):
    net, plant = decay_plant
    with pytest.raises(KeyError, match="Unknown observed channel"):
        plant.calibrate(
            jnp.zeros(3),
            jnp.array([1.0, 2.0, 3.0]),
            [PARAM],
            target="tank",
            observed_channels=["Z"],
        )


def test_plant_calibrate_rejects_empty_free_params(decay_plant):
    net, plant = decay_plant
    with pytest.raises(ValueError, match="free_params must be non-empty"):
        plant.calibrate(jnp.zeros(3), jnp.array([1.0, 2.0, 3.0]), [], target="tank")


@pytest.mark.parametrize(
    "sigma, loss, match",
    [
        ("estimate", "mse", 'requires loss="nll"'),
        ("bogus", "nll", 'sigma must be an array, None or "estimate"'),
        (["estimate"], "nll", "applies to every dataset"),
    ],
)
def test_plant_calibrate_sigma_estimate_validation(decay_plant, sigma, loss, match):
    """sigma="estimate" goes through the same checks as aquakin.calibrate: it
    needs loss="nll" and cannot be an entry of a per-dataset sigma list."""
    net, plant = decay_plant
    with pytest.raises(ValueError, match=match):
        plant.calibrate(
            jnp.zeros(3),
            jnp.array([1.0, 2.0, 3.0]),
            [PARAM],
            target="tank",
            observed_channels=["B"],
            loss=loss,
            sigma=sigma,
        )


def test_plant_calibrate_rejects_shape_mismatch(decay_plant):
    net, plant = decay_plant
    with pytest.raises(ValueError, match="rows but t_obs"):
        plant.calibrate(
            jnp.zeros(5),
            jnp.array([1.0, 2.0, 3.0]),
            [PARAM],
            target="tank",
            observed_channels=["B"],
        )


def test_normalize_observables_rejects_empty_list():
    """calibrate.py:116 -- an explicit empty observables list is rejected."""
    from aquakin.plant.calibrate import _normalize_observables

    with pytest.raises(ValueError, match="observables must be non-empty"):
        _normalize_observables([], "unused", None)


def test_plant_calibrate_free_ic_rejects_non_concentration_unit(two_tank_plant):
    """calibrate.py:384 -- a free_ic on a unit without a per-species state (here
    a mixer) is rejected. Fast: fails at problem setup before any solve."""
    net, plant = two_tank_plant
    from aquakin.plant import MixerUnit

    plant.add_unit(MixerUnit(name="mix", input_port_names=["a", "b"], model=net))
    with pytest.raises(KeyError, match="has no per-species state"):
        plant.calibrate(
            jnp.zeros((3, 1)),
            jnp.array([0.2, 0.4, 0.6]),
            [PARAM],
            target="tank1",
            observed_channels=["B"],
            free_ic=aquakin.FreeICConfig(["mix.A"]),
        )


def test_plant_calibrate_tobs_must_be_nonempty(decay_plant):
    """calibrate.py:444 -- an empty t_obs array is rejected."""
    net, plant = decay_plant
    with pytest.raises(ValueError, match="t_obs must be a non-empty 1-D array"):
        plant.calibrate(
            jnp.zeros((0, 1)),
            jnp.zeros((0,)),
            [PARAM],
            target="tank",
            observed_channels=["B"],
        )


def test_plant_calibrate_multibatch_sigma_length_mismatch(decay_plant):
    """calibrate.py:420 -- a per-dataset sigma list whose length disagrees with
    the number of datasets is rejected."""
    net, plant = decay_plant
    obs = [jnp.zeros((3, 1)), jnp.zeros((3, 1))]
    t = [jnp.array([0.2, 0.4, 0.6]), jnp.array([0.2, 0.4, 0.6])]
    with pytest.raises(ValueError, match="sigma list has 3 entries but there are 2"):
        plant.calibrate(
            obs,
            t,
            [PARAM],
            target="tank",
            observed_channels=["B"],
            y0=[plant.initial_state(), plant.initial_state()],
            loss="nll",
            sigma=[1.0, 1.0, 1.0],
        )


def _decay_stream(plant, params, t_obs):
    sol = plant.solve(t_span=(0.0, float(t_obs[-1])), t_eval=t_obs, params=params)
    return plant.stream(sol, "tank", params).C_named("B")


@pytest.mark.slow  # a plant solve inside an optimizer loop, from several starts
def test_plant_calibrate_start_list_matches_best_of_separate_calls(decay_plant):
    """An explicit start list reaches the plant fit: it keeps the same optimum
    as running each start in its own plant.calibrate call and taking the lowest
    loss, with dict and full-vector starts mixed. The iteration cap leaves the
    two starts at different points, so the list must pick the better one."""
    net, plant = decay_plant
    base = plant.default_parameters()
    gidx = plant.parameter_index(PARAM)
    true_k = float(base[gidx])
    t_obs = jnp.linspace(1.0, 40.0, 8)
    obs_B = _decay_stream(plant, base, t_obs)
    kw = dict(
        target="tank",
        observed_channels=["B"],
        transforms={PARAM: "positive_log"},
        check_finite=False,
    )
    far = base.at[gidx].set(true_k * 0.05)
    near = base.at[gidx].set(true_k * 1.2)
    separate = [
        plant.calibrate(
            obs_B, t_obs, [PARAM], params=p, optimizer=OptimizerConfig(max_iter=2), **kw
        )
        for p in (far, near)
    ]
    assert separate[0].loss != pytest.approx(separate[1].loss, rel=1e-3)
    best = min(separate, key=lambda r: r.loss)
    listed = plant.calibrate(
        obs_B,
        t_obs,
        [PARAM],
        optimizer=OptimizerConfig(max_iter=2, starts=[far, {PARAM: true_k * 1.2}]),
        **kw,
    )
    assert listed.loss == pytest.approx(best.loss, rel=1e-8)
    assert listed.params_named[PARAM] == pytest.approx(best.params_named[PARAM], rel=1e-8)


def test_plant_calibrate_start_list_validation(decay_plant):
    """Malformed plant start lists fail before the optimiser runs."""
    net, plant = decay_plant
    t_obs = jnp.linspace(1.0, 20.0, 5)
    obs = jnp.zeros(5)
    kw = dict(target="tank", observed_channels=["B"], check_finite=False)
    n = plant.default_parameters().shape[0]
    bad = [
        (OptimizerConfig(starts=[{PARAM: 0.1}], n_starts=2), "not both"),
        (OptimizerConfig(n_starts=0), "n_starts must be >= 1"),
        (OptimizerConfig(starts=[]), "at least one start"),
        (OptimizerConfig(starts=[{"simple_decay.nope": 0.1}]), "not a free parameter"),
        (OptimizerConfig(starts=[jnp.full(n + 1, 0.1)]), "full parameter vector"),
    ]
    for opt, msg in bad:
        with pytest.raises(ValueError, match=msg):
            plant.calibrate(obs, t_obs, [PARAM], optimizer=opt, **kw)


def test_plant_calibrate_rejects_unknown_optimizer_method(decay_plant):
    """An unknown ``optimizer.method`` is refused with the ``ValueError`` that
    ``aquakin.calibrate`` raises, naming the valid methods, before any fit runs."""
    net, plant = decay_plant
    with pytest.raises(
        ValueError,
        match=r"optimizer\.method must be one of \('lbfgsb', 'gauss_newton'\); got 'newton'",
    ):
        plant.calibrate(
            jnp.zeros(5),
            jnp.linspace(1.0, 20.0, 5),
            [PARAM],
            target="tank",
            observed_channels=["B"],
            optimizer=OptimizerConfig(method="newton"),
        )


def test_plant_calibrate_start_list_reaches_the_optimiser(decay_plant, monkeypatch):
    """A valid start list is resolved (dict and full-vector starts, by plant
    parameter name) and handed to the multistart runner, the first entry being
    the starting point. The runner is stubbed out, so no plant solve runs (the
    slow test above checks the fit itself)."""
    import aquakin.plant.calibrate as plant_cal

    net, plant = decay_plant
    base = plant.default_parameters()
    gidx = plant.parameter_index(PARAM)
    seen = {}

    class _Stop(Exception):
        pass

    def _capture(cfg, bundle, theta0, opt_bounds, starts=None):
        seen.update(theta0=np.asarray(theta0), starts=[np.asarray(s) for s in starts])
        raise _Stop

    monkeypatch.setattr(plant_cal, "_run_multistart", _capture)
    with pytest.raises(_Stop):
        plant.calibrate(
            jnp.zeros(5),
            jnp.linspace(1.0, 20.0, 5),
            [PARAM],
            target="tank",
            observed_channels=["B"],
            transforms={PARAM: "positive_log"},
            check_finite=False,
            optimizer=OptimizerConfig(starts=[base.at[gidx].set(0.02), {PARAM: 0.5}]),
        )
    # Unconstrained (log) coordinates of the two starts, in list order.
    np.testing.assert_allclose([s[0] for s in seen["starts"]], np.log([0.02, 0.5]))
    np.testing.assert_array_equal(seen["theta0"], seen["starts"][0])


# --- Shared bounds / at_bound / free-IC / sigma="estimate" wiring (#614) ---
#
# These pin what Plant.calibrate hands to the shared machinery without running a
# fit: the objective builder or the multistart runner is stubbed to record its
# arguments and stop. The slow tests below run the real fits.


class _Stop(Exception):
    pass


def _capture_problem(monkeypatch, **kw):
    """Run plant.calibrate up to the objective build and return the resolved
    ``_CalibrationProblem`` (no plant solve runs)."""
    import aquakin.plant.calibrate as plant_cal

    seen = {}

    def _stub(problem, fm, cfg):
        seen["problem"] = problem
        raise _Stop

    # A scoped stub, so the two capture helpers can be used in one test.
    with monkeypatch.context() as m, pytest.raises(_Stop):
        m.setattr(plant_cal, "_build_objective", _stub)
        kw.pop("plant").calibrate(**kw)
    return seen["problem"]


def _capture_start(monkeypatch, **kw):
    """Run plant.calibrate up to the multistart runner and return its
    ``(theta0, opt_bounds, starts)`` (the objective is built, not evaluated)."""
    import aquakin.plant.calibrate as plant_cal

    seen = {}

    def _stub(cfg, bundle, theta0, opt_bounds, starts=None):
        seen.update(theta0=np.asarray(theta0), opt_bounds=opt_bounds, starts=starts)
        raise _Stop

    # A scoped stub, so the two capture helpers can be used in one test.
    with monkeypatch.context() as m, pytest.raises(_Stop):
        m.setattr(plant_cal, "_run_multistart", _stub)
        kw.pop("plant").calibrate(check_finite=False, **kw)
    return seen


def _fit_args(plant, **kw):
    out = dict(
        plant=plant,
        observations=jnp.ones((3, 1)),
        t_obs=jnp.array([1.0, 2.0, 3.0]),
        free_params=[PARAM],
        target="tank",
        observed_channels=["B"],
        transforms={PARAM: "positive_log"},
    )
    out.update(kw)
    return out


def test_plant_param_namespace_reads_model_bounds(monkeypatch):
    """The model-declared bounds of each plant parameter are exposed by name;
    a parameter its model leaves unbounded has no entry. The test removes a bound
    from its model, so it loads its own copy rather than the shared one."""
    from aquakin.plant.calibrate import _PlantParamNamespace

    net = aquakin.load_model_from_file(FIXTURES / "simple_model.yaml")
    plant = single_cstr_plant(net)
    ns = _PlantParamNamespace(plant)
    assert ns.parameter_bounds[PARAM] == tuple(net.parameter_bounds["A_to_B.k"])
    monkeypatch.delitem(net.parameter_bounds, "A_to_B.k")
    assert PARAM not in _PlantParamNamespace(plant).parameter_bounds


def test_plant_calibrate_records_the_data_mean_square(decay_plant, monkeypatch):
    """The plant problem carries the observations' mean square for the default
    mse loss, which the shared driver scales the optimizer's objective by (so a
    fit on data of order 1e-6 is not stopped at its start), and none for nll."""
    _net, plant = decay_plant
    obs = jnp.array([[1e-6], [3e-6], [np.nan]])
    problem = _capture_problem(monkeypatch, **_fit_args(plant, observations=obs))
    assert problem.data_mean_square == pytest.approx(5e-12, rel=1e-12, abs=0)
    nll = _capture_problem(monkeypatch, **_fit_args(plant, loss="nll", sigma=0.1))
    assert nll.data_mean_square is None


def test_plant_calibrate_applies_model_and_explicit_bounds(decay_plant, monkeypatch):
    """The plant fit honours the model-declared bounds by default,
    OptimizerConfig(bounds=) overrides them, use_model_bounds=False drops them,
    and param_halfwidth intersects a box around the start."""
    net, plant = decay_plant
    lo, hi = net.parameter_bounds["A_to_B.k"]

    def _rate_box(opt):
        _b, lb, ub, _ls, _has = _capture_start(monkeypatch, **_fit_args(plant, optimizer=opt))[
            "opt_bounds"
        ]
        return lb[0], ub[0]

    np.testing.assert_allclose(_rate_box(OptimizerConfig()), np.log([lo, hi]))
    np.testing.assert_allclose(
        _rate_box(OptimizerConfig(bounds={PARAM: (0.05, 0.5)})), np.log([0.05, 0.5])
    )
    assert _rate_box(OptimizerConfig(use_model_bounds=False)) == (-np.inf, np.inf)
    k0 = float(plant.default_parameters()[plant.parameter_index(PARAM)])
    np.testing.assert_allclose(
        _rate_box(OptimizerConfig(use_model_bounds=False, param_halfwidth=0.5)),
        [np.log(k0) - 0.5, np.log(k0) + 0.5],
    )
    with pytest.raises(KeyError, match=r"Unknown parameter 'simple_decay\.nope' in bounds"):
        _rate_box(OptimizerConfig(bounds={"simple_decay.nope": (0.1, 1.0)}))


def test_plant_calibrate_start_outside_bounds_is_moved_inside(decay_plant, monkeypatch):
    """A starting value outside the bounds is moved to the nearest bound, with
    the same warning aquakin.calibrate gives."""
    net, plant = decay_plant
    with pytest.warns(RuntimeWarning, match="lies outside its bounds"):
        seen = _capture_start(
            monkeypatch,
            **_fit_args(plant, optimizer=OptimizerConfig(bounds={PARAM: (0.2, 0.5)})),
        )
    assert seen["theta0"][0] == pytest.approx(np.log(0.2))


def test_plant_calibrate_free_ic_per_species_bounds(decay_plant, monkeypatch):
    """Per-species free-IC bounds reach the optimiser, keyed by 'unit.species'
    or (unit, species); a pool the dict leaves out keeps the default."""
    net, plant = decay_plant
    y0 = plant.initial_state()
    seen = _capture_start(
        monkeypatch,
        **_fit_args(
            plant,
            y0=y0,
            free_ic=FreeICConfig(["tank.A", "tank.B"], bounds={("tank", "A"): (0.5, 2.0)}),
        ),
    )
    _b, lb, ub, _ls, _has = seen["opt_bounds"]
    np.testing.assert_allclose(lb[1:], np.log([0.5, 1e-3]))
    np.testing.assert_allclose(ub[1:], np.log([2.0, 1e4]))
    with pytest.raises(KeyError, match="names species that are not fitted"):
        _capture_problem(
            monkeypatch,
            **_fit_args(plant, free_ic=FreeICConfig(["tank.A"], bounds={"tank.B": (1.0, 2.0)})),
        )
    with pytest.raises(ValueError, match="must be distinct"):
        _capture_problem(monkeypatch, **_fit_args(plant, free_ic=FreeICConfig(["tank.A"] * 2)))


def test_plant_calibrate_free_ic_fixed_total(decay_plant, monkeypatch):
    """FreeICConfig(fixed_total=True) fits the split of the pools' total in y0:
    one open log-ratio coordinate for two pools, started at their ratio."""
    net, plant = decay_plant
    plant._build_state_layout()
    start = plant._state_layout["tank"][0]
    y0 = plant.initial_state().at[start : start + 2].set(jnp.asarray([3.0, 1.0]))
    kw = _fit_args(plant, y0=y0, free_ic=FreeICConfig(["tank.A", "tank.B"], fixed_total=True))
    problem = _capture_problem(monkeypatch, **kw)
    assert problem.ic_fixed_total and problem.m_ic_theta == 1
    np.testing.assert_allclose(problem.ic_center_full, [np.log(1.0 / 3.0)])
    _b, lb, ub, _ls, _has = _capture_start(monkeypatch, **kw)["opt_bounds"]
    assert lb[1] == -np.inf and ub[1] == np.inf
    with pytest.raises(ValueError, match="must be positive in C0"):
        _capture_problem(
            monkeypatch,
            **_fit_args(
                plant,
                y0=y0.at[start + 1].set(0.0),
                free_ic=FreeICConfig(["tank.A", "tank.B"], fixed_total=True),
            ),
        )
    with pytest.raises(ValueError, match="takes no bounds"):
        _capture_problem(
            monkeypatch,
            **_fit_args(
                plant,
                y0=y0,
                free_ic=FreeICConfig(["tank.A", "tank.B"], bounds=(1.0, 2.0), fixed_total=True),
            ),
        )


def test_plant_calibrate_sigma_estimate_problem(decay_plant, monkeypatch):
    """sigma="estimate" switches on the concentrated likelihood, counting each
    observed channel's non-missing entries (a NaN observation is masked)."""
    net, plant = decay_plant
    obs = jnp.asarray([[1.0, 0.1], [jnp.nan, 0.2], [0.5, jnp.nan], [0.4, 0.3]])
    problem = _capture_problem(
        monkeypatch,
        **_fit_args(
            plant,
            observations=obs,
            t_obs=jnp.array([1.0, 2.0, 3.0, 4.0]),
            observed_channels=["A", "B"],
            loss="nll",
            sigma="estimate",
        ),
    )
    assert problem.sigma_estimate
    np.testing.assert_array_equal(problem.n_obs_per_output, [3.0, 3.0])
    with pytest.raises(ValueError, match="needs at least one observation of every output"):
        _capture_problem(
            monkeypatch,
            **_fit_args(
                plant,
                observations=obs.at[:, 1].set(jnp.nan),
                t_obs=jnp.array([1.0, 2.0, 3.0, 4.0]),
                observed_channels=["A", "B"],
                loss="nll",
                sigma="estimate",
            ),
        )


def test_plant_calibrate_rejects_inf_and_all_missing_observations(decay_plant):
    net, plant = decay_plant
    kw = dict(target="tank", observed_channels=["B"])
    t = jnp.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="contain inf"):
        plant.calibrate(jnp.array([1.0, jnp.inf, 0.0]), t, [PARAM], **kw)
    with pytest.raises(ValueError, match="every observation is missing"):
        plant.calibrate(jnp.full(3, jnp.nan), t, [PARAM], **kw)


@pytest.mark.slow  # a plant fit with a Laplace posterior
def test_plant_calibrate_at_bound_and_sigma_estimate_fit(decay_plant):
    """A plant fit pushed onto a bound reports it in at_bound and gives that
    parameter a nan Laplace std (not a curvature std); the concentrated
    likelihood returns a noise estimate per observed channel."""
    net, plant = decay_plant
    base = plant.default_parameters()
    k = float(base[plant.parameter_index(PARAM)])
    t_obs = jnp.linspace(1.0, 20.0, 6)
    sol = plant.solve(t_span=(0.0, 20.0), t_eval=t_obs, params=base)
    obs = plant.stream(sol, "tank", base).C[:, :2]
    obs = obs + 0.01 * np.random.default_rng(0).standard_normal(obs.shape)
    with pytest.warns(RuntimeWarning, match="ended on an optimiser bound"):
        result = plant.calibrate(
            obs,
            t_obs,
            [PARAM],
            target="tank",
            observed_channels=["A", "B"],
            params=base.at[plant.parameter_index(PARAM)].set(2.0 * k),
            transforms={PARAM: "positive_log"},
            loss="nll",
            sigma="estimate",
            optimizer=OptimizerConfig(max_iter=20, bounds={PARAM: (1.5 * k, 10.0 * k)}),
            laplace=True,
        )
    assert result.at_bound == {PARAM: "lower"}
    assert result.params_named[PARAM] == pytest.approx(1.5 * k)
    assert np.isnan(result.params_named_std[PARAM])
    assert result.sigma_estimate.shape == (2,)
    assert np.all(np.isfinite(result.sigma_estimate)) and np.all(result.sigma_estimate > 0)


@pytest.mark.slow  # a plant solve inside an optimizer loop
def test_plant_calibrate_free_ic_fixed_total_recovers_split(decay_plant):
    """Recover how a known total of A + B is split at t=0 from the early
    transient, with the total held fixed."""
    net, plant = decay_plant
    plant._build_state_layout()
    start = plant._state_layout["tank"][0]
    true_y0 = plant.initial_state().at[start : start + 2].set(jnp.asarray([3.0, 1.0]))
    t_obs = jnp.linspace(0.2, 6.0, 8)
    sol = plant.solve(t_span=(0.0, 6.0), t_eval=t_obs, y0=true_y0)
    obs = plant.stream(sol, "tank", None).C[:, :2]
    guess_y0 = true_y0.at[start : start + 2].set(jnp.asarray([2.0, 2.0]))
    result = plant.calibrate(
        obs,
        t_obs,
        [PARAM],
        target="tank",
        observed_channels=["A", "B"],
        y0=guess_y0,
        t_span=(0.0, 6.0),
        free_ic=FreeICConfig(["tank.A", "tank.B"], fixed_total=True),
        transforms={PARAM: "positive_log"},
        optimizer=OptimizerConfig(max_iter=80),
    )
    assert result.ic_fractions[0]["tank.A"] == pytest.approx(0.75, rel=2e-2)
    assert sum(result.ic_named[0].values()) == pytest.approx(4.0, rel=1e-10)


def test_plant_calibrate_ic_start_seeds_the_pool_coordinates(decay_plant, monkeypatch):
    """``_SweepPoint.ic_start`` (a profile sweep's warm start) moves the free pools'
    starting coordinates to the given state, leaving their prior centre at
    ``y0``; without it they start at ``y0``."""
    net, plant = decay_plant
    y0 = plant.initial_state()  # tank A = 1.0
    warm = y0.at[0].set(0.25)
    kw = dict(free_ic=FreeICConfig(["tank.A"], bounds=(1e-3, 10.0)), y0=y0)
    cold = _capture_start(monkeypatch, **_fit_args(plant, **kw))
    seeded = _capture_start(monkeypatch, **_fit_args(plant, _sweep_point=_SweepPoint(ic_start=[warm]), **kw))
    assert cold["theta0"][-1] == pytest.approx(np.log(1.0), rel=1e-6, abs=0)
    assert seeded["theta0"][-1] == pytest.approx(np.log(0.25))
    assert seeded["theta0"][0] == pytest.approx(cold["theta0"][0])


def test_progress_reports_each_evaluation_and_cancel_stops_the_fit(decay_plant):
    """A plant fit reports every objective evaluation, and a Cancelled raised from
    the progress callable ends it (it is not mistaken for a failed start)."""
    net, plant = decay_plant
    base = plant.default_parameters()
    gidx = plant.parameter_index(PARAM)
    t_obs = jnp.linspace(1.0, 40.0, 8)
    sol = plant.solve(t_span=(0.0, 40.0), t_eval=t_obs, params=base)
    obs_B = plant.stream(sol, "tank", base).C_named("B")
    kw = dict(
        target="tank",
        observed_channels=["B"],
        params=base.at[gidx].set(float(base[gidx]) * 0.3),
        transforms={PARAM: "positive_log"},
        optimizer=OptimizerConfig(max_iter=60, n_starts=2),
    )

    seen = []
    plant.calibrate(obs_B, t_obs, [PARAM], progress=seen.append, **kw)
    assert [p.done for p in seen] == list(range(1, len(seen) + 1))
    assert {p.stage for p in seen} == {"fit"} and seen[0].total is None
    assert seen[0].message.startswith("start 1 of 2") and seen[-1].message.startswith("start 2")

    def stop_at_third(p):
        if p.done == 3:
            raise aquakin.Cancelled()

    with pytest.raises(aquakin.Cancelled):
        plant.calibrate(obs_B, t_obs, [PARAM], progress=stop_at_third, **kw)


# --- The differentiation settings reach the plant fit ----------------------


def test_plant_calibrate_honours_diff_mode_and_check_finite(decay_plant, monkeypatch):
    """``diff.mode`` and ``diff.check_finite`` reach the fit configuration, as
    for ``aquakin.calibrate``; ``check_finite=False`` given either way turns
    the start-gradient check off. The objective build is stubbed, so nothing
    solves."""
    import aquakin.plant.calibrate as plant_cal

    net, plant = decay_plant
    seen = {}

    def _stub(problem, fm, cfg):
        seen["cfg"] = cfg
        raise _Stop("configuration captured")

    monkeypatch.setattr(plant_cal, "_build_objective", _stub)
    forward = aquakin.DifferentiationConfig(mode="forward", method="through_solve")
    cases = [
        (dict(diff=forward), ("forward", True)),
        (dict(diff=aquakin.DifferentiationConfig(check_finite=False)), ("reverse", False)),
        (dict(check_finite=False), ("reverse", False)),
    ]
    for kw, (mode, check) in cases:
        with pytest.raises(_Stop, match="configuration captured"):
            plant.calibrate(**{k: v for k, v in _fit_args(plant, **kw).items() if k != "plant"})
        assert (seen["cfg"].ad_mode, seen["cfg"].check_finite) == (mode, check), kw


def test_plant_calibrate_refuses_forward_stable_with_the_fit_advice(decay_plant):
    """Forward mode with the reverse-only stable adjoint is refused up front with
    the advice ``aquakin.calibrate`` gives for a fit, not ``plant.solve``'s."""
    net, plant = decay_plant
    diff = aquakin.DifferentiationConfig(mode="forward", method="stable")
    with pytest.raises(ValueError, match=r"the stable discrete adjoint is reverse-only\. Use"):
        plant.calibrate(**{k: v for k, v in _fit_args(plant, diff=diff).items() if k != "plant"})


def test_plant_calibrate_forward_mode_jacobian_matches_fd(decay_plant, monkeypatch):
    """``diff=DifferentiationConfig(mode="forward", method="through_solve")`` with
    the Gauss-Newton optimizer forms the residual Jacobian by forward-mode AD
    through the plant solve, and it equals a central finite difference of the
    ``"mse"`` residual ``sqrt(2 / N) (B(k) - obs)`` in log k, from concrete
    plant solves. The bundle is captured at the multistart runner, after the
    start-gradient check has evaluated the Jacobian once. The step is 1e-4 in
    log k; the stream is smooth in k, so the difference is good to far below
    ``rtol=1e-5``."""
    import aquakin.plant.calibrate as plant_cal

    net, plant = decay_plant
    base = plant.default_parameters()
    gidx = plant.parameter_index(PARAM)
    t_obs = jnp.linspace(1.0, 20.0, 5)
    obs_B = _decay_stream(plant, base, t_obs)
    seen = {}

    def capture(cfg, bundle, theta0, opt_bounds, starts=None, **kw):
        seen.update(bundle=bundle, theta0=theta0)
        raise _Stop("objective captured")

    monkeypatch.setattr(plant_cal, "_run_multistart", capture)
    k0 = 0.5 * float(base[gidx])
    with pytest.raises(_Stop, match="objective captured"):
        plant.calibrate(
            obs_B,
            t_obs,
            [PARAM],
            target="tank",
            observed_channels=["B"],
            t_span=(0.0, 20.0),
            params=base.at[gidx].set(k0),
            transforms={PARAM: "positive_log"},
            priors=None,
            optimizer=OptimizerConfig(method="gauss_newton"),
            diff=aquakin.DifferentiationConfig(mode="forward", method="through_solve"),
        )
    bundle = seen["bundle"]
    assert bundle.use_forward_jac
    h = 1e-4
    up, down = (
        np.asarray(_decay_stream(plant, base.at[gidx].set(k0 * np.exp(s)), t_obs))
        for s in (h, -h)
    )
    fd = np.sqrt(2.0 / t_obs.size) * (up - down) / (2 * h)
    np.testing.assert_allclose(np.asarray(bundle.jac_j(seen["theta0"]))[:, 0], fd, rtol=1e-5)


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_plant_gauss_newton_through_solve_residual_repeats(simple_model, mode, monkeypatch):
    """The Gauss-Newton residual of a ``method="through_solve"`` plant fit can be
    called again and again, in both AD modes, and each call equals the
    ``"mse"`` residual ``sqrt(2 / N) (B(k) - obs)`` from a concrete plant solve
    over the same span (see :func:`tests.helpers.gauss_newton_through_solve_fit` for the case it
    guards). The residual calls run back to back, before any other solve."""
    import aquakin.plant.calibrate as plant_cal

    plant, base, t_obs, obs_B, fit = gauss_newton_through_solve_fit(simple_model, mode, PARAM)
    gidx = plant.parameter_index(PARAM)
    seen = {}

    def capture(cfg, bundle, theta0, opt_bounds, starts=None, **kw):
        seen["bundle"] = bundle
        raise _Stop("objective captured")

    monkeypatch.setattr(plant_cal, "_run_multistart", capture)
    with pytest.raises(_Stop, match="objective captured"):
        plant.calibrate(obs_B, t_obs, [PARAM], params=base, **fit)
    ks = (0.05, 0.06, 0.07)
    residuals = [np.asarray(seen["bundle"].res_j(jnp.asarray([np.log(k)]))) for k in ks]
    for k, residual in zip(ks, residuals, strict=True):
        p = base.at[gidx].set(k)
        sol = plant.solve(t_span=(1.0, 20.0), t_eval=t_obs, params=p)
        B = np.asarray(plant.stream(sol, "tank", p).C_named("B"))
        np.testing.assert_allclose(residual, np.sqrt(2.0 / t_obs.size) * (B - obs_B), rtol=1e-8)


@pytest.mark.slow  # a plant solve inside a Gauss-Newton loop
@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_plant_gauss_newton_through_solve_fit_recovers_parameter(simple_model, mode):
    """A whole Gauss-Newton plant fit with ``method="through_solve"`` runs to
    convergence in both AD modes and recovers, from half of it, the rate
    constant the noise-free data were made with (see
    :func:`tests.helpers.gauss_newton_through_solve_fit`). The data and the fit solve the same span with
    the same solver, so the minimum sits at the true value to within the
    solver's tolerance."""
    plant, base, t_obs, obs_B, fit = gauss_newton_through_solve_fit(simple_model, mode, PARAM)
    gidx = plant.parameter_index(PARAM)
    true_k = float(base[gidx])
    start = base.at[gidx].set(0.5 * true_k)
    result = plant.calibrate(obs_B, t_obs, [PARAM], params=start, **fit)
    assert result.converged
    assert result.params_named[PARAM] == pytest.approx(true_k, rel=1e-6)


def test_plant_calibrate_refuses_negative_observation_times(decay_plant):
    """A plant fit checks its datasets with the reactor fit's checks, including
    the one that observation times are not negative."""
    net, plant = decay_plant
    with pytest.raises(ValueError, match=r"dataset 0: t_obs must be non-negative; got -1\.0"):
        plant.calibrate(
            jnp.zeros(3), jnp.array([-1.0, 1.0, 2.0]), [PARAM], target="tank", observed_channels=["B"]
        )


# --- A kinetic-only parameter vector with a free flow setpoint -------------


@pytest.fixture(scope="module")
def setpoint_plant(simple_model):
    """The single-CSTR plant with a setpoint splitter after the tank: its
    ``split.waste`` outlet carries a fixed setpoint flow (3, of the 10 fed), a
    flow parameter past the kinetic block."""
    from aquakin.plant.mixer import SetpointSplitter

    plant = single_cstr_plant(simple_model)
    plant.add_unit(
        SetpointSplitter(
            name="split",
            model=simple_model,
            output_port_flows={"waste": 3.0},
            remainder_port="out",
        )
    )
    plant.connect("tank", "split.in")
    return simple_model, plant


SETPOINT = "split.waste"


def test_plant_calibrate_moves_a_setpoint_from_a_kinetic_only_vector(setpoint_plant):
    """A ``params`` vector of the kinetic block only is padded with the setpoint
    defaults, so a free setpoint is fitted: the waste flow observed at 4 fits
    the setpoint to 4, as from the full vector. The objective is quadratic in
    the setpoint, so L-BFGS-B reaches it to its tolerance."""
    net, plant = setpoint_plant
    t_obs = jnp.array([1.0, 3.0, 5.0])
    kw = dict(target="split.waste", observed_channels=["Q"], priors=None)
    short = plant.calibrate(jnp.full(3, 4.0), t_obs, [SETPOINT], params=net.default_parameters(), **kw)
    full = plant.calibrate(
        jnp.full(3, 4.0), t_obs, [SETPOINT], params=plant.default_parameters(), **kw
    )
    assert short.params_named[SETPOINT] == pytest.approx(4.0, rel=1e-6)
    assert short.params_named[SETPOINT] == pytest.approx(full.params_named[SETPOINT], rel=1e-9)


def test_plant_identifiability_pads_a_kinetic_only_vector(setpoint_plant, monkeypatch):
    """The plant Fisher information and profile take a kinetic-only ``params``
    as the full vector. The waste flow is the setpoint itself, so its Fisher
    information is ``n / sigma**2`` = 3 for three samples at ``sigma = 1``; a
    profile of the setpoint pins it at each grid value."""
    import aquakin.plant.identifiability as ident
    from aquakin.plant import plant_fisher_information, plant_profile_likelihood

    net, plant = setpoint_plant
    t_obs = jnp.array([1.0, 3.0, 5.0])
    fim = plant_fisher_information(
        plant,
        [("split.waste", ["Q"])],
        t_obs,
        [SETPOINT],
        sigma=1.0,
        params=net.default_parameters(),
        transforms={SETPOINT: "none"},
    )
    np.testing.assert_allclose(fim.matrix, [[3.0]], rtol=1e-8)

    pinned = []

    def _stub(plant, observations, t_obs, free, *, params, **kw):
        pinned.append(float(params[plant.parameter_index(SETPOINT)]))
        raise StepBudgetError("stub")  # a failed solve: every grid point is fitted

    monkeypatch.setattr(ident, "calibrate_plant", _stub)
    with pytest.warns(UserWarning, match="inner fit failed"):
        plant_profile_likelihood(
            plant,
            jnp.full(3, 4.0),
            t_obs,
            [PARAM, SETPOINT],
            grid=[2.0, 5.0],
            profile_param=SETPOINT,
            params=net.default_parameters(),
            target="split.waste",
            observed_channels=["Q"],
            sweep=aquakin.SweepConfig(polish=False),
        )
    assert sorted(pinned) == [2.0, 5.0]


def test_plant_calibrate_weights_each_time_by_its_own_sigma(decay_plant, monkeypatch):
    """#1318: a per-time sigma of shape ``(n_t,)`` with a single observed
    channel weights each residual by its own sigma (``(pred - obs) / sigma``
    per row), as the ``(n_t, 1)`` column does, rather than broadcasting to an
    ``(n_t, n_t)`` matrix."""
    _net, plant = decay_plant
    obs = jnp.array([[0.1], [0.2], [0.4]])
    sg = jnp.array([0.01, 0.02, 0.04])
    pred = jnp.array([[0.11], [0.25], [0.3]])
    expected = np.asarray((pred - obs)[:, 0] / sg)
    for sig in (sg, sg[:, None]):
        problem = _capture_problem(
            monkeypatch, **_fit_args(plant, observations=obs, loss="nll", sigma=sig)
        )
        residual = problem.dataset_static[0][3]
        np.testing.assert_allclose(np.asarray(residual(pred)), expected, rtol=1e-12)


def test_plant_calibrate_shares_the_input_checks(decay_plant):
    """#1342: Plant.calibrate refuses what aquakin.calibrate refuses, through
    the same helpers: an invalid sigma, a sigma with the unweighted mse loss, a
    repeated free parameter, and unknown transform / prior names."""
    _net, plant = decay_plant
    args = {k: v for k, v in _fit_args(plant).items() if k != "plant"}
    with pytest.raises(ValueError, match="dataset 0: sigma must be positive and finite"):
        plant.calibrate(**args, loss="nll", sigma=0.0)
    with pytest.raises(ValueError, match='loss="mse" is unweighted'):
        plant.calibrate(**args, sigma=0.1)
    with pytest.raises(ValueError, match="more than once"):
        plant.calibrate(**{**args, "free_params": [PARAM, PARAM]}, loss="nll", sigma=0.1)
    with pytest.raises(KeyError, match=r"transforms names \['zzz'\]"):
        plant.calibrate(**{**args, "transforms": {"zzz": "none"}}, loss="nll", sigma=0.1)
    with pytest.raises(KeyError, match=r"PriorConfig.extra names \['zzz'\]"):
        plant.calibrate(**args, loss="nll", sigma=0.1,
                        priors=aquakin.PriorConfig(extra={"zzz": (1.0, 1.0)}))
