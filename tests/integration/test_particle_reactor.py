"""Integration tests for ParticleTrackReactor."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from tests.conftest import FIXTURES


def test_constant_track_matches_batch(simple_model):
    """Constant-condition track should match BatchReactor.solve to integration tol."""
    t_end = 10.0
    track = aquakin.Track(
        t=jnp.asarray([0.0, t_end]),
        fields={"T": jnp.asarray([293.15, 293.15])},
    )
    reactor = aquakin.ParticleTrackReactor(simple_model, track, n_save=11)
    C0 = jnp.asarray([1.0, 0.0])
    params = simple_model.default_parameters()
    sol_track = reactor.solve(C0, params=params)

    batch = aquakin.BatchReactor(
        simple_model, aquakin.SpatialConditions.uniform(T=293.15)
    )
    sol_batch = batch.solve(
        C0, params=params, t_span=(0.0, t_end), t_eval=jnp.linspace(0.0, t_end, 11)
    )

    assert jnp.allclose(sol_track.C, sol_batch.C, atol=1e-7, rtol=1e-5)


def test_grad_through_particle_solve(simple_model):
    """``jax.grad`` through the track solve gives the closed-form gradient:
    with ``B(t) = 1 - exp(-k t)`` the loss ``sum_t B(t)**2`` has
    ``dL/dk = sum_t 2 B(t) t exp(-k t)``."""
    track = aquakin.Track(
        t=jnp.asarray([0.0, 5.0]),
        fields={"T": jnp.asarray([293.15, 293.15])},
    )
    reactor = aquakin.ParticleTrackReactor(simple_model, track, n_save=6)
    C0 = jnp.asarray([1.0, 0.0])

    def loss(params):
        sol = reactor.solve(C0, params=params)
        return jnp.sum(sol.C_named("B") ** 2)

    params = simple_model.default_parameters()
    g = jax.grad(loss)(params)
    t = reactor.solve(C0, params=params).t
    decay = jnp.exp(-float(params[0]) * t)
    expected = float(jnp.sum(2.0 * (1.0 - decay) * t * decay))
    # The forward solve matches batch to rtol 1e-5; the gradient is held looser.
    assert float(g[0]) == pytest.approx(expected, rel=1e-3)


def test_track_validates_ascending_time(simple_model):
    with pytest.raises(ValueError, match=r"Track\.t must be strictly ascending"):
        aquakin.Track(
            t=jnp.asarray([0.0, 5.0, 3.0]),
            fields={"T": jnp.asarray([293.15, 293.15, 293.15])},
        )


def test_track_validates_field_length(simple_model):
    with pytest.raises(ValueError, match=r"Track field 'T' has shape \(3,\), expected \(2,\)"):
        aquakin.Track(
            t=jnp.asarray([0.0, 5.0]),
            fields={"T": jnp.asarray([293.15, 293.15, 293.15])},
        )


def test_missing_condition_rejected(simple_model):
    # simple_model requires 'T'; provide nothing.
    track = aquakin.Track(t=jnp.asarray([0.0, 1.0]), fields={})
    with pytest.raises(ValueError, match=r"missing required condition fields: \['T'\]"):
        aquakin.ParticleTrackReactor(simple_model, track)


def test_scavenging_step_affects_OH_path():
    """Step-up in OH_scavenging should suppress bromate yield on the back half."""
    model = aquakin.load_model("ozone_bromate")
    atol = model.atol({"OH": 1e-20}, default=1e-12)

    t = jnp.linspace(0.0, 600.0, 13)
    low = jnp.full_like(t, 1.0e3)
    high = jnp.full_like(t, 1.0e6)

    # Two tracks: low scavenging then high (more product), vs constant high.
    track_step = aquakin.Track(
        t=t,
        fields={
            "pH": jnp.full_like(t, 7.5),
            "T": jnp.full_like(t, 293.15),
            "OH_scavenging": jnp.where(t < 300.0, low, high),
        },
    )
    track_high = aquakin.Track(
        t=t,
        fields={
            "pH": jnp.full_like(t, 7.5),
            "T": jnp.full_like(t, 293.15),
            "OH_scavenging": high,
        },
    )

    C0 = model.concentrations({"O3": 1e-4, "Br-": 1e-5})

    sol_step = aquakin.ParticleTrackReactor(model, track_step, settings=aquakin.SolverSettings(
        atol=atol,
    )).solve(
        C0, params=model.default_parameters()
    )
    sol_high = aquakin.ParticleTrackReactor(model, track_high, settings=aquakin.SolverSettings(
        atol=atol,
    )).solve(
        C0, params=model.default_parameters()
    )

    bro3_step = float(sol_step.C_named("BrO3-")[-1])
    bro3_high = float(sol_high.C_named("BrO3-")[-1])
    assert bro3_step > bro3_high


def test_track_reactor_n_save_minimum(simple_model):
    track = aquakin.Track(
        t=jnp.asarray([0.0, 1.0]),
        fields={"T": jnp.asarray([293.15, 293.15])},
    )
    with pytest.raises(ValueError, match="n_save must be >= 2"):
        aquakin.ParticleTrackReactor(simple_model, track, n_save=1)


def test_integrate_ensemble_distinct_tracks(simple_model):
    tracks = {
        0: aquakin.Track(t=jnp.asarray([0.0, 5.0]), fields={"T": jnp.asarray([293.15, 293.15])}),
        1: aquakin.Track(t=jnp.asarray([0.0, 10.0]), fields={"T": jnp.asarray([293.15, 293.15])}),
        2: aquakin.Track(t=jnp.asarray([0.0, 20.0]), fields={"T": jnp.asarray([293.15, 293.15])}),
    }
    results = aquakin.integrate_ensemble(
        simple_model,
        tracks,
        C0_fn=lambda pid: jnp.asarray([1.0, 0.0]),
        params=simple_model.default_parameters(),
        n_save=3,
    )
    assert set(results.keys()) == {0, 1, 2}
    # Later end times -> more conversion of A -> B.
    final_B = [float(results[i].C_named("B")[-1]) for i in (0, 1, 2)]
    assert final_B[0] < final_B[1] < final_B[2]


def test_particle_direct_adjoint_enables_forward_mode(simple_model):
    """ParticleTrackReactor now accepts adjoint=; DirectAdjoint makes the track
    solve forward-mode differentiable (jacfwd). The output ``sum_t B(t)`` has
    the closed-form derivative ``sum_t t exp(-k t)``."""

    track = aquakin.Track(t=jnp.linspace(0.0, 10.0, 11),
                          fields={"T": jnp.full(11, 293.15)})
    reactor = aquakin.ParticleTrackReactor(
        simple_model, track,
        settings=aquakin.SolverSettings(
            diff=aquakin.DifferentiationConfig(mode="forward", method="through_solve"),
        ))
    C0 = jnp.asarray([1.0, 0.0])

    def out(p):
        return jnp.sum(reactor.solve(C0, params=p).C_named("B"))

    params = simple_model.default_parameters()
    J = jax.jacfwd(out)(params)
    t = reactor.solve(C0, params=params).t
    expected = float(jnp.sum(t * jnp.exp(-float(params[0]) * t)))
    assert float(J[0]) == pytest.approx(expected, rel=1e-3)


def test_integrate_ensemble_forwards_adjoint_and_dtmax(simple_model):
    """integrate_ensemble forwards adjoint/dtmax to each per-track reactor."""
    from aquakin.integrate.particle import integrate_ensemble

    tracks = {
        i: aquakin.Track(t=jnp.linspace(0.0, 10.0, 11),
                         fields={"T": jnp.full(11, 293.15)})
        for i in range(2)
    }
    res = integrate_ensemble(
        simple_model, tracks, lambda pid: jnp.asarray([1.0, 0.0]),
        simple_model.default_parameters(),
        settings=aquakin.SolverSettings(
            diff=aquakin.DifferentiationConfig(mode="forward", method="through_solve"),
            integrator=aquakin.IntegratorConfig(dtmax=1.0),
        ),
    )
    assert set(res) == {0, 1}
    for sol in res.values():
        assert jnp.all(jnp.isfinite(sol.C))


@pytest.fixture(scope="module")
def dose_decay_model():
    """A -> B at ``k [A] f`` with a dimensionless dose factor ``f``. A track
    spanning ``f`` over four decades cannot be written as a temperature, which
    is refused off the kelvin scale (#1591)."""
    return aquakin.load_model_from_file(FIXTURES / "dose_decay.yaml")


def test_short_spike_in_track_is_not_stepped_over(dose_decay_model):
    """A one-second spike in a 1000 s track (a particle passing a UV lamp) is
    resolved at default settings: ``A(T) = exp(-k * integral of f dt)`` for the
    rate ``k * [A] * f``. The adaptive step used to
    grow past the spike with no stage inside it and return ``exp(-k * f0 * T)``
    (0.905 against 0.333)."""
    model = dose_decay_model
    t = np.array([0.0, 636.5, 637.0, 637.5, 1000.0])
    f = np.array([1e-3, 1e-3, 20.0, 1e-3, 1e-3])
    track = aquakin.Track(t=jnp.asarray(t), fields={"f": jnp.asarray(f)})
    sol = aquakin.ParticleTrackReactor(model, track, n_save=5).solve(jnp.asarray([1.0, 0.0]))
    exact = np.exp(-0.1 * np.trapezoid(f, t))
    # Linear interpolation of f is exact for the trapezoid dose; the adaptive
    # solve is held a decade above its default rtol (1e-6).
    assert float(sol.C[-1, 0]) == pytest.approx(exact, rel=1e-5)


@pytest.mark.parametrize("scale", [1e-2, 1e-5])
def test_default_atol_follows_a_start_below_the_reference(reference_one_model, scale):
    """A track started ``scale`` times below the model's reference
    concentration is solved to the accuracy ``rtol`` gives at the reference:
    ``A(t) = scale exp(-k t)``. The unscaled floor gave 2.4e-3 and 0.47."""
    track = aquakin.Track(t=jnp.asarray([0.0, 50.0]), fields={"T": jnp.asarray([293.15, 293.15])})
    sol = aquakin.ParticleTrackReactor(reference_one_model, track, n_save=11).solve(
        jnp.asarray([scale, 0.0])
    )
    exact = scale * np.exp(-0.1 * np.asarray(sol.t))
    # rtol 1e-6 accumulates to ~4e-5 over the span; 2e-4 leaves a factor of five.
    np.testing.assert_allclose(sol.C_named("A"), exact, rtol=2e-4, atol=0)


def test_order5_track_lands_on_both_samples_and_save_times(dose_decay_model):
    """With ``order=5`` the track's steps land on its samples and on the save
    times together: the spike is resolved and every saved value is a step end,
    ``A(t) = exp(-k * dose(t))`` with the trapezoid dose of the linear ``f``."""
    t = np.array([0.0, 636.5, 637.0, 637.5, 1000.0])
    f = np.array([1e-3, 1e-3, 20.0, 1e-3, 1e-3])
    track = aquakin.Track(t=jnp.asarray(t), fields={"f": jnp.asarray(f)})
    settings = aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(order=5))
    sol = aquakin.ParticleTrackReactor(
        dose_decay_model, track, n_save=9, settings=settings
    ).solve(jnp.asarray([1.0, 0.0]))
    ts = np.asarray(sol.t)
    # The dose of the piecewise-linear f to s: exact as a trapezoid over the
    # samples before s and s itself.
    knots = [np.append(t[t < s], s) for s in ts]
    dose = np.array([np.trapezoid(np.interp(x, t, f), x) for x in knots])
    # The adaptive solve at the default rtol 1e-6, held a decade above it.
    np.testing.assert_allclose(np.asarray(sol.C[:, 0]), np.exp(-0.1 * dose), rtol=1e-5)
