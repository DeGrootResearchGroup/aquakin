"""Reactor–plant parity: a one-CSTR plant answers as the reactor does.

A plant of one CSTR fed a constant influent is the same system as a
:class:`~aquakin.TanksInSeries` of one tank with that inlet: ``dC/dt = (Q/V)
(C_in - C) + R(C)``. The plant reaches it through its unit, recycle and stream
layers; the reactor through the finite-volume core. Every quantity both can
compute must agree: the trajectory, the steady state, the sensitivity of the
outlet to a rate constant, the Fisher information and a calibration over the
same window. On the A -> B decay model each is also checked against its closed
form, so agreement cannot come from both sides sharing an error.

The decay CSTR (``shared_cstr_plant``: V = 100, Q = 10, A_in = 1, A(0) = 1,
B(0) = 0) has, with ``D = Q/V`` and ``s = k + D``,

    A(t) = A* + (1 - A*) exp(-s t),   A* = D / s,   B(t) = 1 - A(t)

(``A + B`` obeys ``d(A+B)/dt = D (1 - (A+B))`` from 1, so it stays 1), whose
derivative in ``k`` is ``dB/dk = -dA*/dk (1 - exp(-s t)) + (1 - A*) t exp(-s t)``
with ``dA*/dk = -D / s**2``.

Both solves run at the default ``rtol = 1e-6``. A trajectory is compared at
``1e-5`` of each species' largest value (a decade above the solver's
tolerance); a sensitivity, or anything built on one, at ``1e-4`` (the
solver's error in the state carries into its derivative; measured 6e-7).

Part of #1611 (step 1).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import SpatialConditions, TanksInSeries
from aquakin.core.tolerance import default_atol
from aquakin.integrate.fisher import Experiment
from aquakin.plant import Plant
from aquakin.plant.identifiability import plant_fisher_information
from tests.helpers import load_model_file, model_files, tank_class

#: The decay model's rate constant and the tank's dilution rate Q/V (1/s).
K, D = 0.1, 0.1
#: The decay plant's parameter name, and the reactor's.
PLANT_K, REACTOR_K = "simple_decay.A_to_B.k", "A_to_B.k"
#: Initial state and inlet of the decay CSTR.
C0, INLET = jnp.asarray([1.0, 0.0]), jnp.asarray([1.0, 0.0])
#: Agreement of two adaptive solves at the default rtol 1e-6.
TRAJECTORY_RTOL = 1e-5
#: Agreement of sensitivities, and of what is built from them.
SENSITIVITY_RTOL = 1e-4
#: The sampling times of the decay fits: from the start, and from later on.
FROM_START = jnp.linspace(0.0, 40.0, 9)
LATER = jnp.linspace(2.5, 40.0, 9)
SIGMA = 0.01
#: Scaled residual the steady solves stop at.
STEADY_TOL = 1e-10


def closed_A(t, k=K):
    s = k + D
    a_star = D / s
    return a_star + (1.0 - a_star) * np.exp(-s * np.asarray(t))


def closed_dB_dk(t, k=K):
    t = np.asarray(t)
    s = k + D
    a_star, da_star = D / s, -D / s**2
    return -da_star * (1.0 - np.exp(-s * t)) + (1.0 - a_star) * t * np.exp(-s * t)


@pytest.fixture(scope="module")
def decay_tank(simple_model):
    """The same system as one tank in series: residence time V/Q = 10 s."""
    return TanksInSeries(simple_model, SpatialConditions.uniform(T=293.15), 1, 1.0 / D, inlet=INLET)


# --- trajectory and steady state ----------------------------------------------


def test_the_decay_plant_follows_the_closed_form_and_the_reactor(shared_cstr_plant, decay_tank):
    """The plant's outlet equals the reactor's at every saved time, and both
    equal the closed form ``A(t)``, ``B(t) = 1 - A(t)``."""
    t = jnp.linspace(0.0, 40.0, 17)
    assert np.asarray(shared_cstr_plant.initial_state()) == pytest.approx(np.asarray(C0), abs=0)
    plant = np.asarray(
        shared_cstr_plant.stream(shared_cstr_plant.solve(t_span=(0.0, 40.0), t_eval=t), "tank").C
    )
    reactor = np.asarray(decay_tank.solve(C0, (0.0, 40.0), t).C)
    closed = np.stack([closed_A(t), 1.0 - closed_A(t)], axis=1)
    np.testing.assert_allclose(plant, reactor, rtol=0, atol=TRAJECTORY_RTOL)
    np.testing.assert_allclose(plant, closed, rtol=0, atol=TRAJECTORY_RTOL)


def test_the_decay_plant_steady_state_is_the_closed_form_and_the_reactors(
    shared_cstr_plant, decay_tank
):
    """``A* = D/(k + D)`` and ``B* = k/(k + D)`` from the plant's steady solve
    and the reactor's. Both solves stop at a scaled residual of ``STEADY_TOL``;
    the state is then off by at most that over the slowest rate, D = 0.1 1/s,
    so 1e-9, and the comparison allows ten times that."""
    plant = shared_cstr_plant.steady_state(tol=STEADY_TOL)
    reactor = decay_tank.steady_state(tol=STEADY_TOL)
    assert plant.converged and bool(reactor.converged)
    expected = np.asarray([D / (K + D), K / (K + D)])
    np.testing.assert_allclose(np.asarray(plant.state), expected, rtol=1e-8)
    np.testing.assert_allclose(np.asarray(reactor.C[-1]), expected, rtol=1e-8)


# --- every shipped model ------------------------------------------------------

#: The shipped models, by name: each runs in a one-CSTR plant and in one tank.
SHIPPED = sorted(
    p.removeprefix("aquakin/models/").removesuffix(".yaml")
    for p in model_files()
    if p.startswith("aquakin/models/")
)
#: Models run in the fast tier; each other one compiles a plant and a reactor
#: solve of 10-30 s, so it runs under ``slow``.
FAST_MODELS = {"asm1"}

#: Tank volume and feed flow, in the model's units: a residence time of half a
#: time unit, so the one-unit window holds two residence times.
VOLUME, FLOW = 1000.0, 2000.0


def one_cstr_plant(model):
    """A one-CSTR plant on ``model`` at its default conditions, fed its default
    concentrations (no feed temperature, so the tank's conditions apply)."""
    plant = Plant("one_cstr", time_unit=model.time_unit)
    plant.add_unit(
        tank_class(model)(
            name="tank",
            model=model,
            volume=VOLUME,
            input_port_names=["inlet"],
            conditions=model.condition_defaults(),
        )
    )
    feed = model.influent(base="defaults", Q=FLOW)
    plant.add_influent("feed", feed, to="tank.inlet")
    return plant, feed


@pytest.mark.parametrize(
    "name",
    [n if n in FAST_MODELS else pytest.param(n, marks=pytest.mark.slow) for n in SHIPPED],
)
def test_a_one_cstr_plant_of_every_shipped_model_matches_one_tank_in_series(name):
    """On every shipped model, the plant's outlet equals the one-tank reactor's
    at every saved time over two residence times, each species to 1e-5 of its
    largest value (or of its solver noise floor, ``default_atol``); and the trajectory moves (a comparison of two constant
    states would show nothing)."""
    model = load_model_file(f"aquakin/models/{name}.yaml")
    plant, feed = one_cstr_plant(model)
    t = jnp.linspace(0.0, 1.0, 11)
    y0 = plant.initial_state()
    on_plant = np.asarray(plant.stream(plant.solve(t_span=(0.0, 1.0), t_eval=t), "tank").C)
    tank = TanksInSeries(
        model,
        SpatialConditions.uniform(**model.condition_defaults()),
        1,
        VOLUME / FLOW,
        inlet=np.asarray(feed.C[0]),
    )
    on_reactor = np.asarray(tank.solve(y0, (0.0, 1.0), t).C)
    # A species that stays at zero (wats_sewer's S_O, at 1e-23) is compared
    # against the solver's noise floor for it, not against its own round-off.
    scale = np.maximum(np.abs(on_reactor).max(axis=0), np.asarray(default_atol(y0)))
    assert np.max(np.abs(on_reactor[-1] - on_reactor[0]) / scale) > 0.1
    np.testing.assert_allclose(on_plant / scale, on_reactor / scale, rtol=0, atol=TRAJECTORY_RTOL)


# --- sensitivity and Fisher information ---------------------------------------


def test_the_plant_outlet_sensitivity_is_the_closed_form_and_the_reactors(
    shared_cstr_plant, decay_tank
):
    """``dB/dk`` at the sampling times: the plant's reverse-mode
    ``dynamic_sensitivity`` (the stable adjoint), the reactor's ``jax.jacrev``
    through its solve and the closed form agree.

    About 13 s, nearly all compiling the plant's stable adjoint and the
    reactor's reverse solve: the one fast-tier check of both reverse routes on
    the same system against the closed form, so it stays in the fast tier."""
    on_plant = shared_cstr_plant.dynamic_sensitivity(
        output_fn=lambda sol: sol.C_named("tank", "B"),
        t_span=(0.0, 40.0),
        t_eval=LATER,
        wrt=[PLANT_K],
    )
    on_reactor = jax.jacrev(lambda p: decay_tank.solve(C0, (0.0, 40.0), LATER, params=p).C[:, 1])(
        jnp.asarray([K])
    )
    expected = closed_dB_dk(LATER)
    np.testing.assert_allclose(np.ravel(on_plant), expected, rtol=SENSITIVITY_RTOL)
    np.testing.assert_allclose(np.ravel(on_reactor), expected, rtol=SENSITIVITY_RTOL)


def test_the_plant_fisher_information_over_a_window_from_zero_is_the_reactors(
    shared_cstr_plant, decay_tank
):
    """The Fisher information of ``k`` from B sampled from t = 2.5 on, both
    solves starting at t = 0 (the plant's window given as ``t_span``):
    ``sum((dB/dk)**2) / sigma**2``, on the plant, on the reactor and in closed form."""
    expected = np.sum(closed_dB_dk(LATER) ** 2) / SIGMA**2
    on_reactor = aquakin.fisher_information(
        decay_tank,
        Experiment(C0=C0, t_obs=LATER, sigma=SIGMA, observed_species=["B"]),
        [REACTOR_K],
        transforms={REACTOR_K: "none"},
    )
    on_plant = plant_fisher_information(
        shared_cstr_plant,
        [("tank", ["B"])],
        LATER,
        [PLANT_K],
        sigma=SIGMA,
        t_span=(0.0, 40.0),
        transforms={PLANT_K: "none"},
    )
    assert float(on_reactor.matrix[0, 0]) == pytest.approx(expected, rel=SENSITIVITY_RTOL)
    assert float(on_plant.matrix[0, 0]) == pytest.approx(expected, rel=SENSITIVITY_RTOL)



def test_the_plant_fisher_information_by_default_starts_at_zero_as_the_reactors(
    shared_cstr_plant, decay_tank
):
    """B sampled from t = 2.5 on, the plant given no window: its solve starts at
    t = 0, as the reactor's always does, so the Fisher information is the
    closed form's ``sum((dB/dk)**2) / sigma**2`` on both."""
    expected = np.sum(closed_dB_dk(LATER) ** 2) / SIGMA**2
    on_reactor = aquakin.fisher_information(
        decay_tank,
        Experiment(C0=C0, t_obs=LATER, sigma=SIGMA, observed_species=["B"]),
        [REACTOR_K],
        transforms={REACTOR_K: "none"},
    )
    on_plant = plant_fisher_information(
        shared_cstr_plant,
        [("tank", ["B"])],
        LATER,
        [PLANT_K],
        sigma=SIGMA,
        transforms={PLANT_K: "none"},
    )
    assert float(on_reactor.matrix[0, 0]) == pytest.approx(expected, rel=SENSITIVITY_RTOL)
    assert float(on_plant.matrix[0, 0]) == pytest.approx(expected, rel=SENSITIVITY_RTOL)

# --- calibration --------------------------------------------------------------


def fit_both(plant, tank, t_obs, **plant_kwargs):
    """Fit ``k`` to the closed-form B at ``t_obs`` from k = 0.03, on the reactor
    with :func:`aquakin.calibrate` and on the plant with ``Plant.calibrate``;
    no priors, so the data alone place the optimum."""
    observed = jnp.asarray(1.0 - closed_A(t_obs))
    on_reactor = aquakin.calibrate(
        tank,
        C0,
        observed,
        t_obs,
        [REACTOR_K],
        observed_species=["B"],
        initial_params=jnp.asarray([0.03]),
        transforms={REACTOR_K: "positive_log"},
        priors=None,
        laplace=False,
    )
    start = plant.default_parameters().at[plant.parameter_index(PLANT_K)].set(0.03)
    on_plant = plant.calibrate(
        observed,
        t_obs,
        [PLANT_K],
        target="tank",
        observed_channels=["B"],
        params=start,
        transforms={PLANT_K: "positive_log"},
        priors=None,
        **plant_kwargs,
    )
    assert on_reactor.converged and on_plant.converged
    return on_reactor.params_named[REACTOR_K], on_plant.params_named[PLANT_K]


def test_plant_and_reactor_calibration_recover_k_from_data_from_t0(shared_cstr_plant, decay_tank):
    """Data sampled from t = 0: the reactor fit and the plant fit both recover
    the k the data were made with (the data are exact, so to the solves'
    accuracy), and so agree with each other."""
    on_reactor, on_plant = fit_both(shared_cstr_plant, decay_tank, FROM_START)
    assert on_reactor == pytest.approx(K, rel=SENSITIVITY_RTOL)
    assert on_plant == pytest.approx(K, rel=SENSITIVITY_RTOL)


def test_plant_and_reactor_calibration_agree_on_later_data_over_one_window(
    shared_cstr_plant, decay_tank
):
    """Data sampled from t = 2.5, the plant's solve given the reactor's window
    ``t_span = (0, 40)`` (the reactor always starts at 0): both recover k."""
    on_reactor, on_plant = fit_both(shared_cstr_plant, decay_tank, LATER, t_span=(0.0, 40.0))
    assert on_reactor == pytest.approx(K, rel=SENSITIVITY_RTOL)
    assert on_plant == pytest.approx(K, rel=SENSITIVITY_RTOL)


def test_plant_and_reactor_calibration_agree_on_later_data_by_default(
    shared_cstr_plant, decay_tank
):
    """Data sampled from t = 2.5, the plant given no window: both solves start at
    t = 0, so both fits recover the k the data were made with."""
    on_reactor, on_plant = fit_both(shared_cstr_plant, decay_tank, LATER)
    assert on_reactor == pytest.approx(K, rel=SENSITIVITY_RTOL)
    assert on_plant == pytest.approx(K, rel=SENSITIVITY_RTOL)
