"""Fits that run the model as the experiment was run: conditions that vary in time,
scheduled doses, and a profile over several batches.

``temperature_decay`` decays at ``k [A] T / 293.15``, so a ramp ``T = 293.15 (1 + a t)``
gives ``A = A0 exp(-k (t + a t^2 / 2))``, and a dose ``d`` at ``t_d`` adds its own decay
from there. A stirred tank fed ``A = 1`` at dilution rate ``D`` has the same form about
its steady state. Every gradient and fit is checked against those closed forms.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import (
    BatchReactor,
    DifferentiationConfig,
    Dose,
    Event,
    OptimizerConfig,
    Run,
    SolverSettings,
    VaryingConditions,
)
from aquakin.integrate.batch_run import split_runs
from aquakin.integrate.segmented_adjoint import segmented_adjoint_solve
from tests.helpers import single_cstr_plant

A_RAMP = 0.02  # per second
RAMP = VaryingConditions(T=f"293.15*(1 + {A_RAMP}*t)")
T_OBS = np.array([2.0, 5.0, 8.0, 12.0, 20.0])
C0 = jnp.array([1.0, 0.0])
K, K_NAME = 0.13, "A_to_B.k"
TIGHT = SolverSettings(rtol=1e-9)
STABLE = DifferentiationConfig(method="stable")
THROUGH = DifferentiationConfig(method="through_solve")
FORWARD = DifferentiationConfig(mode="forward", method="through_solve")


def warped(t):
    """The ramp's integrated clock: ``A = A0 exp(-k warped(t))``."""
    return t + A_RAMP * t**2 / 2


def closed_form(k, doses=(), a0=1.0, xp=np):
    """``A`` at ``T_OBS`` under the ramp, with ``doses`` of ``(time, amount)``; a sample
    at the time of a dose is taken before it."""
    out = a0 * xp.exp(-k * warped(T_OBS))
    for t_d, amount in doses:
        after = np.where(t_d < T_OBS, 1.0, 0.0)
        out = out + after * amount * xp.exp(-k * (warped(T_OBS) - warped(t_d)))
    return out


@pytest.fixture(scope="module")
def reactor(temperature_decay_model):
    return BatchReactor(temperature_decay_model, RAMP, settings=TIGHT)


# --- The solve ----------------------------------------------------------------


def test_a_ramp_solve_matches_the_closed_form(reactor):
    sol = reactor.solve(C0, (0.0, 20.0), jnp.asarray(T_OBS), params=jnp.array([K]))
    np.testing.assert_allclose(sol.C[:, 0], closed_form(K), rtol=1e-7)


def test_a_record_reads_on_the_clock_of_the_solve(temperature_decay_model):
    """The same ramp as a record in minutes, solved in minutes, is the same run."""
    t_min = np.array([0.0, 20.0]) / 60.0
    record = VaryingConditions(T=(t_min, 293.15 * (1 + A_RAMP * np.array([0.0, 20.0]))))
    sol = BatchReactor(temperature_decay_model, record, settings=TIGHT).solve(
        C0, (0.0, 20.0 / 60.0), T_OBS / 60.0, params=jnp.array([K]), time_unit="min"
    )
    np.testing.assert_allclose(sol.C[:, 0], closed_form(K), rtol=1e-7)


def test_a_feature_between_two_samples_is_not_stepped_over(temperature_decay_model):
    """A one-second heat pulse in a quiet hour is integrated."""
    pulse = VaryingConditions(T="293.15 + 293.15e3*(step(t - 3000) - step(t - 3001))")
    sol = BatchReactor(temperature_decay_model, pulse, settings=TIGHT).solve(
        C0, (0.0, 3600.0), params=jnp.array([1e-4])
    )
    assert float(sol.C[-1, 0]) == pytest.approx(np.exp(-1e-4 * (3600.0 + 1e3)), rel=1e-6)


def test_a_dose_adds_its_amount_at_each_time(reactor):
    doses = [(5.0, 0.4), (10.0, 0.2)]
    sol = reactor.solve(
        C0,
        (0.0, 20.0),
        jnp.asarray(T_OBS),
        params=jnp.array([K]),
        events=[Dose({"A": [0.4, 0.2]}, at=[5.0, 10.0])],
    )
    np.testing.assert_allclose(sol.C[:, 0], closed_form(K, doses), rtol=1e-7)
    assert sol.events_log == [(5.0, "dose A"), (10.0, "dose A")]


def test_forward_sensitivity_under_a_ramp_matches_the_closed_form(reactor):
    _, S = reactor.solve_sensitivity(
        C0, (0.0, 20.0), jnp.asarray(T_OBS), params=jnp.array([K]), sens_params=[K_NAME]
    )
    np.testing.assert_allclose(S[:, 0, 0], -warped(T_OBS) * closed_form(K), rtol=1e-6)


def test_fisher_information_under_a_ramp_matches_the_closed_form(temperature_decay_model):
    """In minutes, so the ramp must be read on the clock of ``t_obs``."""
    ramp = VaryingConditions(T=f"293.15*(1 + {60 * A_RAMP}*t)")
    reactor = BatchReactor(temperature_decay_model, ramp, settings=TIGHT)
    run = aquakin.Experiment(C0, T_OBS / 60.0, 0.1, observed_species=["A"], time_unit="min")
    fim = aquakin.fisher_information(reactor, [run], [K_NAME], params=jnp.array([K]))
    exact = np.sum((warped(T_OBS) * closed_form(K) / 0.1) ** 2)
    assert float(fim.physical()[0, 0]) == pytest.approx(exact, rel=1e-6)


# --- The segmented stable adjoint -----------------------------------------------


def test_segmented_adjoint_matches_the_closed_form_gradient(temperature_decay_model):
    """By the rate constant, by a dose's size and by the ramp's slope, all read
    from the parameter vector."""
    model = temperature_decay_model

    def rhs(t, y, q):
        return model.dCdt(y, q[:1], {"T": 293.15 * (1 + q[2:] * t)}, 0)

    doses = [Event(at_times=[5.0, 10.0], apply=lambda t, y, q: y.at[0].add(q[1]))]
    weights = jnp.array([1.0, -2.0, 0.5, 3.0, 1.5])

    def loss(q):
        out = segmented_adjoint_solve(
            rhs, C0, q, (0.0, 20.0), jnp.asarray(T_OBS), doses, rtol=1e-10, atol=1e-12
        )
        return jnp.sum(weights * out[:, 0])

    def exact(q):
        def clock(t):
            return t + q[2] * t**2 / 2

        out = jnp.exp(-q[0] * clock(T_OBS))
        for t_d in (5.0, 10.0):
            out += jnp.where(t_d < T_OBS, q[1] * jnp.exp(-q[0] * (clock(T_OBS) - clock(t_d))), 0.0)
        return jnp.sum(weights * out)

    q = jnp.array([K, 0.4, A_RAMP])
    value, grad = jax.value_and_grad(loss)(q)
    assert float(value) == pytest.approx(float(exact(q)), rel=1e-8)
    np.testing.assert_allclose(grad, jax.grad(exact)(q), rtol=1e-7)


def test_segmented_adjoint_gives_the_initial_state_gradient_through_a_dose_at_the_start():
    """A sample at ``t0`` reports ``y0`` itself; a dose there that scales the state
    scales everything after it."""
    k = jnp.array([0.3])
    times = jnp.array([0.0, 1.0])
    scale = [Event(at_times=[0.0], apply=lambda t, y, q: 2.0 * y)]

    def loss(y0):
        out = segmented_adjoint_solve(
            lambda t, y, q: -q[0] * y, y0, k, (0.0, 1.0), times, scale, rtol=1e-10, atol=1e-12
        )
        return out[0, 0] + 10.0 * out[1, 0]

    grad = jax.grad(loss)(jnp.array([1.0]))
    np.testing.assert_allclose(grad, [1.0 + 20.0 * np.exp(-0.3)], rtol=1e-8)


# --- Fits ------------------------------------------------------------------------


@pytest.mark.parametrize("diff", [STABLE, THROUGH, FORWARD], ids=["stable", "through", "forward"])
def test_calibrate_recovers_a_rate_from_a_dosed_ramp(reactor, diff):
    """The ramp as a record, in place of the reactor's own conditions."""
    record = VaryingConditions(T=([0.0, 20.0], [293.15, 293.15 * (1 + 20.0 * A_RAMP)]))
    doses = [Dose({"A": 0.4}, at=5.0), Dose({"A": 0.2}, at=10.0)]
    run = Run(C0, record, doses)
    reactor = BatchReactor(
        reactor.model, aquakin.OperatingConditions(T=293.15), settings=TIGHT
    )
    fit = aquakin.calibrate(
        reactor,
        run,
        closed_form(K, [(5.0, 0.4), (10.0, 0.2)]),
        T_OBS,
        [K_NAME],
        initial_params=jnp.array([0.05]),
        observed_species=["A"],
        diff=diff,
        optimizer=OptimizerConfig(method="gauss_newton"),
        laplace=aquakin.LaplaceConfig(method="gauss_newton"),
    )
    assert fit.params_named[K_NAME] == pytest.approx(K, rel=1e-6)
    band = fit.predictive_band(reactor, run, T_OBS, draws=np.asarray(fit.params), observed_species=["A"])
    np.testing.assert_allclose(band.median[:, 0], closed_form(K, [(5.0, 0.4), (10.0, 0.2)]), rtol=1e-5)
    # From the state alone it would leave the ramp and the doses out.
    with pytest.raises(ValueError, match="C0 is a plain state"):
        fit.predictive_band(reactor, C0, T_OBS)


def test_each_batch_is_run_its_own_way(temperature_decay_model):
    """Three batches, one ramped, one dosed and one at the reactor's constant
    conditions, fitted in minutes: only each batch's own run gives the rate back."""
    reactor = BatchReactor(
        temperature_decay_model, aquakin.OperatingConditions(T=293.15), settings=TIGHT
    )
    ramp = VaryingConditions(T=f"293.15*(1 + {60 * A_RAMP}*t)")
    after = np.where(T_OBS > 5.0, 0.4 * np.exp(-K * (T_OBS - 5.0)), 0.0)
    data = [closed_form(K), np.exp(-K * T_OBS) + after, np.exp(-K * T_OBS)]
    fit = aquakin.calibrate(
        reactor,
        [Run(C0, ramp), Run(C0, events=[Dose({"A": 0.4}, at=5.0 / 60.0)]), C0],
        data,
        [T_OBS / 60.0] * 3,
        [K_NAME],
        initial_params=jnp.array([0.05]),
        observed_species=["A"],
        time_unit="min",
        diff=STABLE,
        optimizer=OptimizerConfig(method="gauss_newton"),
        laplace=False,
    )
    assert fit.params_named[K_NAME] == pytest.approx(K, rel=1e-6)
    assert fit.loss < 1e-14


def test_plant_calibrate_recovers_a_rate_from_a_dosed_tank(simple_model):
    """A tank fed A = 1 at D = 0.1 /s, dosed twice."""
    plant, k, D = single_cstr_plant(simple_model), 0.07, 0.1
    y0 = plant.initial_state()
    steady = D / (D + k)
    a = steady + (float(y0[0]) - steady) * np.exp(-(D + k) * T_OBS)
    for t_d, amount in ((5.0, 0.5), (10.0, 0.25)):
        a += np.where(t_d < T_OBS, amount * np.exp(-(D + k) * (T_OBS - t_d)), 0.0)
    name = "simple_decay.A_to_B.k"
    start = plant.default_parameters().at[plant.parameter_index(name)].set(0.03)
    fit = plant.calibrate(
        a,
        T_OBS,
        [name],
        target="tank",
        observed_channels=["A"],
        params=start,
        y0=Run(events=[Dose({"tank.A": [0.5, 0.25]}, at=[5.0, 10.0])]),
        integrator=aquakin.IntegratorConfig(rtol=1e-9),
        optimizer=OptimizerConfig(method="gauss_newton"),
    )
    assert fit.params_named[name] == pytest.approx(k, rel=1e-6)


def test_profile_over_two_batches_is_the_joint_fit_at_each_point(temperature_decay_model):
    """A rate and a free starting pool per batch, over a warm and a cold batch: each
    point of the joint profile is the best joint loss at that rate, which for a pool
    entering linearly is the weighted least-squares one."""
    reactor = BatchReactor(
        temperature_decay_model, aquakin.OperatingConditions(T=293.15), settings=TIGHT
    )
    sigma, warm = 0.01, 1.1
    noise = np.random.default_rng(3).normal(scale=sigma, size=(2, T_OBS.size))
    y = [np.exp(-K * T_OBS) + noise[0], np.exp(-K * warm * T_OBS) + noise[1]]
    grid = np.linspace(0.12, 0.14, 5)

    def best(k):
        shapes = [np.exp(-k * T_OBS), np.exp(-k * warm * T_OBS)]
        left = [d - s * (s @ d) / (s @ s) for d, s in zip(y, shapes, strict=True)]
        return 0.5 * sum(r @ r for r in left) / sigma**2

    profile = aquakin.profile_likelihood(
        reactor,
        [C0, Run(C0, aquakin.OperatingConditions(T=293.15 * warm))],
        y,
        [T_OBS, T_OBS],
        [K_NAME],
        grid=grid,
        profile_param=K_NAME,
        observed_species=["A"],
        sigma=sigma,
        free_ic=aquakin.FreeICConfig(["A"]),
        optimizer=OptimizerConfig(method="gauss_newton"),
        diff=STABLE,
    )
    exact = np.array([best(k) for k in grid])
    np.testing.assert_allclose(profile.delta_loss, exact - exact.min(), atol=1e-4)
    assert profile.ci[0] is not None and profile.ci[1] is not None


def test_a_jitted_dosed_plant_solve_is_the_eager_one(simple_model):
    """Traced parameters take the segmented adjoint's forward pass, whose states and
    event log are those of the event driver."""
    plant = single_cstr_plant(simple_model)
    doses = [Dose({"tank.A": 0.5}, at=[0.0, 5.0], name="feed"), Dose({"tank.B": 1.0}, at=5.0)]

    def solve(p):
        return plant.solve((0.0, 20.0), jnp.asarray(T_OBS), params=p, events=doses, rtol=1e-9)

    p = plant.default_parameters()
    eager, logs = solve(p), []

    def states(p):
        sol = solve(p)
        logs.append(sol.events_log)
        return sol.state

    np.testing.assert_allclose(jax.jit(states)(p), eager.state, rtol=1e-7)
    assert logs[0] == eager.events_log == [(0.0, "feed"), (5.0, "feed"), (5.0, "dose tank.B")]


# --- What is refused ----------------------------------------------------------------


def _fit(reactor, start, **kw):
    return aquakin.calibrate(
        reactor, start, closed_form(K), T_OBS, [K_NAME], observed_species=["A"], **kw
    )


@pytest.mark.parametrize(
    ("event", "message"),
    [
        (Event(cond_fn=lambda t, y, p: y[0] - 0.5, name="low A"), "state event 'low A'"),
        (Event(at_times=[5.0], terminal=True, name="stop"), "terminal event 'stop'"),
        (Dose({"A": 1.0}, at=500.0), "no time of 'dose A' is within the run, from 0 to 20"),
    ],
    ids=["state", "terminal", "outside"],
)
def test_a_fit_refuses_an_event_it_cannot_follow(reactor, event, message):
    with pytest.raises(ValueError, match=message):
        _fit(reactor, Run(C0, events=[event]))


@pytest.mark.parametrize("at", [-1.0, [-1.0, 5.0]], ids=["only", "one of two"])
def test_a_dose_before_the_batch_starts_is_refused(reactor, at):
    with pytest.raises(ValueError, match="'dose A' has a time of -1, before the batch starts"):
        _fit(reactor, Run(C0, events=[Dose({"A": 1.0}, at=at)]))


def test_a_dose_at_the_last_sample_alone_is_refused(reactor):
    """A sample is taken before a dose made at its time, so this one is never seen."""
    with pytest.raises(ValueError, match="changes no prediction"):
        _fit(reactor, Run(C0, events=[Dose({"A": 1.0}, at=20.0)]))


def test_a_dose_partly_after_the_last_sample_warns(reactor):
    run = Run(C0, events=[Dose({"A": 0.4}, at=[5.0, 30.0])])
    with pytest.warns(RuntimeWarning, match="1 of the 2 times of 'dose A' are at or after"):
        _fit(reactor, run, diff=STABLE, laplace=False, optimizer=OptimizerConfig(max_iter=1))


def _other_takers(reactor, plant):
    """Every other public function that takes an initial state, each given a ``Run``."""
    run = Run(C0, events=[Dose({"A": 1.0}, at=1.0)])
    tank = Run(plant.initial_state(), events=[Dose({"tank.A": 1.0}, at=1.0)])
    p, q, span, name = jnp.array([K]), plant.default_parameters(), (0.0, 2.0), "simple_decay.A_to_B.k"
    design = [aquakin.Experiment(run, jnp.array([1.0, 2.0]), 0.1)]
    return {
        "solve": lambda: reactor.solve(run, span),
        "solve_sensitivity": lambda: reactor.solve_sensitivity(run, span, params=p, sens_params=[K_NAME]),
        "sensitivity": lambda: aquakin.sensitivity(reactor, run, p, lambda s: s.C[-1, 0], t_span=span),
        "fisher_information": lambda: aquakin.fisher_information(reactor, design, [K_NAME]),
        "optimize_experiment": lambda: aquakin.optimize_experiment(reactor, design, [K_NAME]),
        "Plant.solve": lambda: plant.solve(span, y0=tank),
        "Plant.solve_sensitivity": lambda: plant.solve_sensitivity(q, [name], t_span=span, y0=tank),
        "plant_fisher_information": lambda: aquakin.plant.plant_fisher_information(
            plant, [("tank", ["A"])], [1.0, 2.0], [name], sigma=0.1, y0=tank
        ),
    }


def test_a_function_that_makes_no_doses_refuses_a_run(temperature_decay_model, simple_model):
    """Never read as its plain state, which would drop the doses without a word."""
    reactor = BatchReactor(temperature_decay_model, aquakin.OperatingConditions(T=293.15))
    for name, call in _other_takers(reactor, single_cstr_plant(simple_model)).items():
        with pytest.raises(TypeError, match="takes a plain initial state, not a Run"):
            call()
            pytest.fail(f"{name} accepted a Run")


def test_only_a_run_is_read_as_one():
    """Arrays, lists of arrays and dicts pass through untouched, the same objects."""
    for start in (C0, [C0, C0], np.ones(2), [1.0, 0.0], {"start": C0, "events": []}, None):
        plain, runs = split_runs(start)
        assert plain is start and runs is None


def test_a_dose_of_an_unknown_species_is_refused(reactor):
    with pytest.raises(KeyError, match="unknown species 'a'"):
        _fit(reactor, Run(C0, events=[Dose({"a": 1.0}, at=1.0)]))


def test_a_plant_fit_refuses_a_runs_conditions(simple_model):
    plant = single_cstr_plant(simple_model)
    with pytest.raises(ValueError, match="conditions are a batch reactor's"):
        plant.calibrate(
            np.ones(2),
            [1.0, 2.0],
            ["simple_decay.A_to_B.k"],
            target="tank",
            observed_channels=["A"],
            y0=Run(conditions=RAMP),
        )


def test_a_dose_time_has_no_derivative_and_says_so(reactor):
    """Never a silent zero: moving a dose changes the answer."""

    def late(t_dose):
        return reactor.solve(C0, (0.0, 20.0), events=[Dose({"A": 1.0}, at=t_dose)]).C[-1, 0]

    with pytest.raises(TypeError, match="a Dose's times"):
        jax.grad(late)(5.0)


def test_a_record_that_ends_before_the_solve_warns(temperature_decay_model):
    record = VaryingConditions(T=([0.0, 5.0], [293.15, 300.0]))
    with pytest.warns(RuntimeWarning, match="record of condition 'T' covers t = 0 to 5"):
        BatchReactor(temperature_decay_model, record).solve(C0, (0.0, 20.0))


def test_a_ramp_in_celsius_is_refused(temperature_decay_model):
    reactor = BatchReactor(temperature_decay_model, VaryingConditions(T="20 + 0.1*t"))
    with pytest.raises(ValueError, match="BatchReactor: condition 'T'"):
        reactor.solve(C0, (0.0, 20.0))


@pytest.mark.parametrize("diff", [STABLE, THROUGH], ids=["stable", "through_solve"])
def test_a_fit_refuses_a_ramp_in_celsius(temperature_decay_model, diff):
    """Checked before the fit, whose trace could not read the values."""
    reactor = BatchReactor(temperature_decay_model, VaryingConditions(T="20 + 0.1*t"))
    with pytest.raises(ValueError, match="BatchReactor: condition 'T'"):
        _fit(reactor, C0, diff=diff)


def test_a_tool_that_reads_constant_conditions_refuses_varying_ones(reactor, simple_model):
    with pytest.raises(AttributeError, match="vary in time"):
        aquakin.sensitivity(
            reactor, C0, jnp.array([K]), lambda sol: sol.C[-1, 0], t_span=(0.0, 1.0)
        )
    with pytest.raises(ValueError, match="PlugFlowReactor takes conditions that are constant"):
        aquakin.PlugFlowReactor(simple_model, RAMP, length=1.0, velocity=1.0, n_points=5)
