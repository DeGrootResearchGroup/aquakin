"""Plant Fisher information and profile likelihood.

A single CSTR fed a constant influent, on a three-reaction model:
``A -> B`` (``k1``), ``B ->`` (``k2``) and ``D -> E`` (``k3``). The effluent
``A`` has a closed form, ``A(t) = A* + (A0 - A*) exp(-(D + k1) t)`` with
``A* = D A_in / (D + k1)`` and dilution ``D = Q / V``, so the Fisher
information it carries about ``k1`` can be checked exactly. ``k3`` moves only
``D`` and ``E``, which are never observed: the data cannot see it.
"""

import warnings
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import LaplaceConfig, OptimizerConfig
from aquakin.plant import (
    CSTRUnit,
    NoiseConfig,
    Plant,
    PlantObservable,
    SensorSet,
    plant_fisher_information,
    plant_profile_likelihood,
    plant_rank_sensor_sets,
)
from aquakin.plant.influent import InfluentSeries

_MODEL = """\
model:
  name: chain
  version: "1.0"
  description: "A -> B -> (sink), and an unobserved D -> E."
  references: []
species:
  - {name: A, units: mol/L, default_concentration: 1.0}
  - {name: B, units: mol/L, default_concentration: 0.0}
  - {name: D, units: mol/L, default_concentration: 1.0}
  - {name: E, units: mol/L, default_concentration: 0.0}
conditions:
  - {name: T, units: K, default: 293.15}
reactions:
  - name: r1
    rate: "k1 * [A]"
    parameters:
      k1: {value: 0.2, units: "1/d", bounds: [1.0e-3, 10.0], transform: positive_log}
    stoichiometry: {A: -1, B: +1}
  - name: r2
    rate: "k2 * [B]"
    parameters:
      k2: {value: 0.3, units: "1/d", bounds: [1.0e-3, 10.0], transform: positive_log}
    stoichiometry: {B: -1}
  - name: r3
    rate: "k3 * [D]"
    parameters:
      k3: {value: 0.5, units: "1/d", bounds: [1.0e-3, 10.0], transform: positive_log}
    stoichiometry: {D: -1, E: +1}
"""

K1, K2, K3 = "chain.r1.k1", "chain.r2.k2", "chain.r3.k3"
Q, V = 10.0, 100.0
DIL = Q / V
T_OBS = jnp.linspace(0.5, 20.0, 12)
SIGMA = 0.01


def _plant(net, a_in=1.0):
    plant = Plant("chain_cstr", time_unit="d")
    plant.add_unit(
        CSTRUnit(
            name="tank",
            model=net,
            volume=V,
            input_port_names=["inlet"],
            conditions={"T": 293.15},
        )
    )
    feed = jnp.asarray([a_in, 0.0, 1.0, 0.0])
    plant.add_influent(
        "feed",
        InfluentSeries(
            t=jnp.asarray([0.0, 100.0]), Q=jnp.asarray([Q, Q]), C=jnp.stack([feed, feed]), model=net
        ),
        to="tank.inlet",
    )
    return plant


def _two_tank_plant(net):
    """Two of the CSTRs in series, the feed into the first."""
    plant = Plant("chain_two_cstr", time_unit="d")
    for name in ("tank1", "tank2"):
        plant.add_unit(CSTRUnit(name=name, model=net, volume=V,
                                input_port_names=["inlet"], conditions={"T": 293.15}))
    plant.connect("tank1", "tank2.inlet")
    feed = jnp.asarray([1.0, 0.0, 1.0, 0.0])
    plant.add_influent("feed", InfluentSeries(
        t=jnp.asarray([0.0, 100.0]), Q=jnp.asarray([Q, Q]), C=jnp.stack([feed, feed]),
        model=net), to="tank1.inlet")
    return plant


@pytest.fixture(scope="module")
def net(tmp_path_factory):
    path = tmp_path_factory.mktemp("chain") / "chain.yaml"
    path.write_text(_MODEL)
    return aquakin.load_model_from_file(path)


@pytest.fixture(scope="module")
def plant(net):
    return _plant(net)


def _effluent_A(k1, t, a0=1.0, a_in=1.0):
    """Closed-form effluent A of the CSTR (it starts at ``a0``)."""
    a_star = DIL * a_in / (DIL + k1)
    return a_star + (a0 - a_star) * jnp.exp(-(DIL + k1) * t)


def _observations(plant, params, observables, t_obs=T_OBS):
    sol = plant.solve(t_span=(0.0, float(t_obs[-1])), t_eval=t_obs, params=params)
    cols = [plant.stream(sol, o.stream, params).C_named(c) for o in observables for c in o.channels]
    return jnp.stack(cols, axis=1)


# --- Fisher information ------------------------------------------------------


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_matches_closed_form(plant, mode):
    """F for k1 from effluent A equals sum (dA/dk1)^2 / sigma^2, with dA/dk1
    from the closed form -- in log k1 and, with no transform, in k1 itself."""
    k1 = 0.2
    t = np.asarray(T_OBS)
    dA = np.asarray(jax.vmap(jax.grad(_effluent_A), in_axes=(None, 0))(k1, T_OBS))
    expected = np.sum(dA**2) / SIGMA**2
    kw = dict(sigma=SIGMA, t_span=(0.0, float(t[-1])), mode=mode)
    obs = [("tank", ["A"])]
    phys = plant_fisher_information(plant, obs, T_OBS, [K1], transforms={K1: "none"}, **kw)
    logk = plant_fisher_information(plant, obs, T_OBS, [K1], **kw)
    np.testing.assert_allclose(phys.matrix, [[expected]], rtol=1e-4)
    np.testing.assert_allclose(logk.matrix, [[expected * k1**2]], rtol=1e-4)
    assert logk.transforms == ["positive_log"]
    assert logk.values == pytest.approx({K1: k1})
    assert logk.std()[K1] == pytest.approx(expected**-0.5, rel=1e-4)


def test_forward_matches_jacobian_built_from_solve_sensitivity(plant):
    """The forward mode is the hand-built J = S[obs rows] * theta / sigma (the
    tank's outlet is its state), with a per-channel sigma and a mask."""
    params = plant.default_parameters()
    sigma = jnp.asarray([0.01, 0.02])
    mask = np.ones((T_OBS.shape[0], 2), dtype=bool)
    mask[::3, 1] = False
    fim = plant_fisher_information(
        plant,
        [PlantObservable("tank", ("A", "B"))],
        T_OBS,
        [K1, K2, K3],
        sigma=sigma,
        mask=mask,
        t_span=(0.0, 20.0),
    )
    _, _, S = plant.solve_sensitivity(params, [K1, K2, K3], t_span=(0.0, 20.0), t_eval=T_OBS)
    theta = np.asarray([params[plant.parameter_index(n)] for n in (K1, K2, K3)])
    J = np.asarray(S)[:, :2, :] * theta / np.asarray(sigma)[None, :, None]
    J = np.where(mask[..., None], J, 0.0).reshape(-1, 3)
    np.testing.assert_allclose(fim.jacobian, J, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(fim.matrix, J.T @ J, rtol=1e-10)
    # k3 moves only the unobserved D and E: no information about it.
    assert np.all(fim.matrix[2] == 0.0)


def test_forward_and_reverse_agree(plant):
    """The variational solve and the stable discrete adjoint give the same
    information for a multi-channel, multi-parameter design."""
    kw = dict(sigma=[0.01, 0.02], t_span=(0.0, 20.0))
    obs = [("tank", ["A", "B"])]
    fwd = plant_fisher_information(plant, obs, T_OBS, [K1, K2], mode="forward", **kw)
    rev = plant_fisher_information(plant, obs, T_OBS, [K1, K2], mode="reverse", **kw)
    np.testing.assert_allclose(fwd.matrix, rev.matrix, rtol=1e-3)
    assert abs(fwd.matrix[0, 1]) > 1e-2 * np.sqrt(fwd.matrix[0, 0] * fwd.matrix[1, 1])


def test_equals_gauss_newton_laplace_hessian(plant):
    """At a Plant.calibrate point (loss='nll', Gauss-Newton Laplace, no priors)
    the reverse-mode information is the Laplace Hessian: the two differentiate
    the same solve in the same coordinates."""
    obs = [PlantObservable("tank", ("A", "B"))]
    truth = plant.default_parameters()
    data = _observations(plant, truth, obs)
    sigma = jnp.asarray([0.01, 0.02])
    start = truth.at[plant.parameter_index(K1)].set(0.25)
    result = plant.calibrate(
        data,
        T_OBS,
        [K1, K2],
        observables=obs,
        t_span=(0.0, 20.0),
        params=start,
        loss="nll",
        sigma=sigma,
        priors=None,
        optimizer=OptimizerConfig(max_iter=3),
        laplace=LaplaceConfig(method="gauss_newton"),
    )
    fim = plant_fisher_information(
        plant,
        obs,
        T_OBS,
        [K1, K2],
        sigma=sigma,
        t_span=(0.0, 20.0),
        params=result.params,
        mode="reverse",
    )
    np.testing.assert_allclose(fim.matrix, np.asarray(result.hessian_unconstrained), rtol=1e-8)


def test_runs_add_and_relative_sigma(net, plant):
    """Two runs (one with its own plant, at another influent) sum their
    information; a relative sigma is sigma * |y| at the assumed parameters."""
    other = _plant(net, a_in=2.0)
    obs = [("tank", ["A"])]
    t2 = jnp.linspace(1.0, 10.0, 5)
    kw = dict(free_params=[K1], sigma=SIGMA)
    one = plant_fisher_information(plant, obs, T_OBS, t_span=(0.0, 20.0), **kw)
    two = plant_fisher_information(other, obs, t2, t_span=(0.0, 10.0), **kw)
    both = plant_fisher_information(
        [plant, other], obs, [T_OBS, t2], t_span=[(0.0, 20.0), (0.0, 10.0)], **kw
    )
    np.testing.assert_allclose(both.matrix, one.matrix + two.matrix, rtol=1e-10)
    solo = plant_fisher_information([other], obs, t2, t_span=(0.0, 10.0), **kw)
    np.testing.assert_allclose(solo.matrix, two.matrix, rtol=1e-12)

    rel = plant_fisher_information(
        other, obs, t2, [K1], sigma=0.05, relative_sigma=True, t_span=(0.0, 10.0)
    )
    absolute = plant_fisher_information(
        other,
        obs,
        t2,
        [K1],
        sigma=0.05 * np.abs(np.asarray(_effluent_A(0.2, t2, a_in=2.0)))[:, None],
        t_span=(0.0, 10.0),
    )
    np.testing.assert_allclose(rel.matrix, absolute.matrix, rtol=1e-6)


def test_priors_add_precision(plant):
    """priors=PriorConfig(...) adds (d physical / d theta / std)^2 on the diagonal."""
    kw = dict(sigma=SIGMA, t_span=(0.0, 20.0))
    obs = [("tank", ["A"])]
    bare = plant_fisher_information(plant, obs, T_OBS, [K1, K3], **kw)
    with_prior = plant_fisher_information(
        plant, obs, T_OBS, [K1, K3], priors=aquakin.PriorConfig(extra={K3: (0.5, 0.1)}), **kw
    )
    added = with_prior.matrix - bare.matrix
    np.testing.assert_allclose(added, [[0.0, 0.0], [0.0, (0.5 / 0.1) ** 2]], atol=1e-9)


def test_fisher_input_validation(plant):
    obs = [("tank", ["A"])]
    with pytest.raises(ValueError, match="mode must be one of"):
        plant_fisher_information(plant, obs, T_OBS, [K1], sigma=SIGMA, mode="sideways")
    with pytest.raises(KeyError, match="Unknown plant parameter"):
        plant_fisher_information(plant, obs, T_OBS, ["chain.r1.kx"], sigma=SIGMA)
    with pytest.raises(KeyError, match="Unknown observed channel"):
        plant_fisher_information(plant, [("tank", ["Z"])], T_OBS, [K1], sigma=SIGMA)
    with pytest.raises(ValueError, match="strictly ascending"):
        plant_fisher_information(plant, obs, T_OBS[::-1], [K1], sigma=SIGMA)
    with pytest.raises(ValueError, match="y0 has 3 entries but there are 2 runs"):
        plant_fisher_information(plant, obs, [T_OBS, T_OBS], [K1], sigma=SIGMA, y0=[None] * 3)
    with pytest.raises(ValueError, match="plant has 2 entries but there are 1 runs"):
        plant_fisher_information([plant, plant], obs, T_OBS, [K1], sigma=SIGMA)
    with pytest.raises(ValueError, match="sigma must be positive"):
        plant_fisher_information(plant, obs, T_OBS, [K1], sigma=0.0)
    with pytest.raises(ValueError, match="mask leaves no observation"):
        plant_fisher_information(plant, obs, T_OBS, [K1], sigma=SIGMA, mask=False)
    with pytest.raises(ValueError, match="free_params must be non-empty"):
        plant_fisher_information(plant, obs, T_OBS, [], sigma=SIGMA)
    with pytest.raises(ValueError, match="sigma_floor must be >= 0"):
        plant_fisher_information(
            plant, obs, T_OBS, [K1], sigma=SIGMA, relative_sigma=True, sigma_floor=-1.0
        )
    with pytest.raises(ValueError, match="run 0: t_obs must be a non-empty 1-D array"):
        plant_fisher_information(plant, obs, jnp.ones((2, 2)), [K1], sigma=SIGMA)
    zero = plant.default_parameters().at[plant.parameter_index(K1)].set(0.0)
    with pytest.raises(ValueError, match=r"'chain\.r1\.k1' has transform 'positive_log'"):
        plant_fisher_information(plant, obs, T_OBS, [K1], sigma=SIGMA, params=zero)
    with pytest.raises(ValueError, match=r"'chain\.r1\.k1' has transform 'logit'"):
        plant_fisher_information(
            plant, obs, T_OBS, [K1], sigma=SIGMA, params=zero, transforms={K1: "logit"}
        )


def test_reverse_mode_solves_with_the_given_integrator(plant):
    """``integrator`` reaches the reverse-mode plant solve: a step budget too
    small for the run fails it."""
    with pytest.raises(RuntimeError, match="step budget \\(max_steps=2\\)"):
        plant_fisher_information(
            plant,
            [("tank", ["A"])],
            T_OBS,
            [K1],
            sigma=SIGMA,
            mode="reverse",
            integrator=aquakin.IntegratorConfig(max_steps=2),
        )


def test_runs_must_share_the_parameter_names(net, plant, simple_model):
    """A per-run plant built on another model has other parameters: rejected
    before any solve, naming the run."""
    other = Plant("decay_tank", time_unit="s")
    other.add_unit(
        CSTRUnit(
            name="tank",
            model=simple_model,
            volume=V,
            input_port_names=["inlet"],
            conditions={"T": 293.15},
        )
    )
    with pytest.raises(ValueError, match="run 1: its plant has different parameters"):
        plant_fisher_information(
            [plant, other], [("tank", ["A"])], [T_OBS, T_OBS], [K1], sigma=SIGMA
        )


def test_whole_stream_observable_is_every_channel(plant):
    """An observable with no channels observes every species of the stream,
    in model order -- the same information as naming them all."""
    kw = dict(sigma=SIGMA, t_span=(0.0, 20.0))
    whole = plant_fisher_information(plant, ["tank"], T_OBS, [K1, K3], **kw)
    named = plant_fisher_information(plant, [("tank", ["A", "B", "D", "E"])], T_OBS, [K1, K3], **kw)
    np.testing.assert_allclose(whole.jacobian, named.jacobian, rtol=1e-12)
    # D and E see k3, so the whole stream identifies it where A and B alone cannot.
    assert whole.matrix[1, 1] > 0.0


# --- Profile likelihood ------------------------------------------------------


@pytest.mark.slow  # a Plant.calibrate fit per grid point
def test_profile_of_identified_parameter_matches_laplace(plant):
    """k1 is identified by effluent A and B: its likelihood-ratio interval
    brackets the truth and agrees with the Laplace interval (the problem is
    near-linear at this noise level)."""
    obs = [PlantObservable("tank", ("A", "B"))]
    truth = plant.default_parameters()
    data = _observations(plant, truth, obs)
    sigma = jnp.asarray([0.01, 0.01])
    kw = dict(observables=obs, t_span=(0.0, 20.0), loss="nll", sigma=sigma, priors=None)
    fim = plant_fisher_information(plant, obs, T_OBS, [K1, K2], sigma=sigma, t_span=(0.0, 20.0))
    sd_log = float(np.sqrt(fim.covariance()[0, 0]))  # marginal std of log k1
    grid = 0.2 * np.exp(np.linspace(-3.0, 3.0, 9) * sd_log)
    prof = plant_profile_likelihood(plant, data, T_OBS, [K1, K2], grid=grid, profile_param=K1, **kw)
    lo, hi = prof.ci
    assert lo is not None and hi is not None
    assert lo < 0.2 < hi
    # Laplace 95% interval in log k1: exp(+/- 1.96 sd).
    assert np.log(lo) == pytest.approx(np.log(0.2) - 1.96 * sd_log, abs=0.1 * sd_log)
    assert np.log(hi) == pytest.approx(np.log(0.2) + 1.96 * sd_log, abs=0.1 * sd_log)
    assert prof.mle == pytest.approx(0.2, rel=0.5 * sd_log)


@pytest.mark.slow  # a Plant.calibrate fit per grid point
def test_profile_of_unobserved_parameter_is_flat(plant):
    """k3 moves nothing observed: the profile is flat and the interval open on
    both sides."""
    obs = [PlantObservable("tank", ("A",))]
    truth = plant.default_parameters()
    data = _observations(plant, truth, obs)
    prof = plant_profile_likelihood(
        plant,
        data,
        T_OBS,
        [K1, K3],
        grid=[0.05, 0.2, 0.5, 2.0, 5.0],
        profile_param=K3,
        observables=obs,
        t_span=(0.0, 20.0),
        sigma=jnp.asarray([SIGMA]),
        priors=None,
    )
    assert prof.ci == (None, None)
    assert np.nanmax(prof.delta_loss) < 1e-6
    assert all(f is not None for f in prof.fits)


def test_profile_wires_each_grid_point_into_plant_calibrate(plant, monkeypatch):
    """With Plant.calibrate stubbed, the sweep pins the profiled value at its
    slot, drops it from the free set, warm-starts from the neighbour (one start,
    the neighbour's parameters and fitted state), shares one compiled-objective
    cache, forces laplace=False and forwards the remaining keywords."""
    import aquakin.plant.identifiability as ident

    idx = plant.parameter_index(K1)
    idx2 = plant.parameter_index(K2)
    calls = []

    def fake_calibrate(plant_, observations, t_obs, free, **kw):
        k1 = float(kw["params"][idx])
        calls.append(dict(kw, free=free, k1=k1))
        return SimpleNamespace(
            loss=100.0 * (k1 - 0.3) ** 2,
            params=kw["params"].at[idx2].add(1.0),  # mark the fit's re-fitted k2
            C0_fitted=[jnp.full(4, k1)],
        )

    monkeypatch.setattr(ident, "calibrate_plant", fake_calibrate)
    grid = [0.1, 0.2, 0.3, 0.4, 0.5]
    prof = plant_profile_likelihood(
        plant,
        jnp.zeros((T_OBS.shape[0], 1)),
        T_OBS,
        [K1, K2],
        grid=grid,
        profile_param=K1,
        free_ic=aquakin.FreeICConfig(["tank.A"]),
        optimizer=OptimizerConfig(n_starts=3),
        observables=[("tank", ["A"])],
        t_span=(0.0, 20.0),
        sweep=aquakin.SweepConfig(polish=False),
    )
    assert [c["k1"] for c in calls] == pytest.approx([0.3, 0.4, 0.5, 0.2, 0.1])
    assert all(c["free"] == [K2] and c["laplace"] is False for c in calls)
    assert all(c["observables"] == [("tank", ["A"])] and c["t_span"] == (0.0, 20.0) for c in calls)
    assert len({id(c["_sweep_point"].compiled_cache) for c in calls}) == 1
    cold, warm = calls[0], calls[1]
    assert cold["optimizer"].n_starts == 3 and cold["_sweep_point"].ic_start is None
    assert warm["optimizer"].n_starts == 1
    # Warm from the anchor's fit: its re-fitted k2 (marked +1) and its state.
    assert float(warm["params"][idx2]) == pytest.approx(float(cold["params"][idx2]) + 1.0)
    assert float(warm["_sweep_point"].ic_start[0][0]) == pytest.approx(0.3)
    # The profile is the stub's parabola: minimum at 0.3, delta = 100 dk^2.
    assert prof.mle == 0.3 and prof.profiled == K1
    np.testing.assert_allclose(prof.delta_loss, [4.0, 1.0, 0.0, 1.0, 4.0])
    # The interval of that parabola, exact under quadratic interpolation.
    lo, hi = prof.ci
    assert lo == pytest.approx(0.3 - np.sqrt(1.92 / 100.0), rel=1e-12)
    assert hi == pytest.approx(0.3 + np.sqrt(1.92 / 100.0), rel=1e-12)


def test_a_plant_profile_with_two_ranges_names_the_one_its_interval_leaves_out(plant, monkeypatch):
    """The plant's profile gives the reactor's warning (#2267), once."""
    import aquakin.plant.identifiability as ident

    grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    rise = dict(zip(grid, [1.0, 0.1, 6.0, 5.0, 1.0, 0.0, 4.0], strict=True))
    idx = plant.parameter_index(K1)

    def fake_calibrate(plant_, observations, t_obs, free, **kw):
        k1 = round(float(kw["params"][idx]), 6)
        return SimpleNamespace(loss=rise[k1], params=kw["params"], C0_fitted=None, converged=True)

    monkeypatch.setattr(ident, "calibrate_plant", fake_calibrate)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prof = plant_profile_likelihood(
            plant,
            jnp.zeros((T_OBS.shape[0], 1)),
            T_OBS,
            [K1, K2],
            grid=grid,
            profile_param=K1,
            delta=1.92,
            observables=[("tank", ["A"])],
            sweep=aquakin.SweepConfig(polish=False),
        )
    ours = [w for w in caught if "also fit" in str(w.message)]
    assert len(ours) == 1 and "grid values 0.1 to 0.2 too" in str(ours[0].message)
    assert ours[0].filename == __file__
    assert 0.4 < prof.ci[0] < 0.5 and 0.6 < prof.ci[1] < 0.7


def test_profile_without_free_ic_passes_no_pool_start(plant, monkeypatch):
    """Without free_ic a warm point passes no ``_SweepPoint.ic_start`` (the fit has no
    pools to seed), and the default parameters seed the cold fit."""
    import aquakin.plant.identifiability as ident

    calls = []

    def fake_calibrate(plant_, observations, t_obs, free, **kw):
        calls.append(kw)
        return SimpleNamespace(loss=0.0, params=kw["params"], C0_fitted=[jnp.zeros(4)])

    monkeypatch.setattr(ident, "calibrate_plant", fake_calibrate)
    plant_profile_likelihood(
        plant,
        jnp.zeros((T_OBS.shape[0], 1)),
        T_OBS,
        [K1, K2],
        grid=[0.1, 0.2],
        profile_param=K1,
        observables=[("tank", ["A"])],
        sweep=aquakin.SweepConfig(polish=False),
    )
    assert all(c["_sweep_point"].ic_start is None for c in calls)
    default_k2 = float(plant.default_parameters()[plant.parameter_index(K2)])
    assert float(calls[0]["params"][plant.parameter_index(K2)]) == default_k2


def test_profile_input_validation(plant):
    obs = [("tank", ["A"])]
    kw = dict(observables=obs, sigma=jnp.asarray([SIGMA]))
    data = jnp.zeros((T_OBS.shape[0], 1))
    with pytest.raises(KeyError, match="Unknown profile_param"):
        plant_profile_likelihood(plant, data, T_OBS, [K1], grid=[0.1], profile_param="x.y", **kw)
    with pytest.raises(ValueError, match="free_params is empty"):
        plant_profile_likelihood(plant, data, T_OBS, [K1], grid=[0.1], profile_param=K1, **kw)
    with pytest.raises(ValueError, match="grid must be a non-empty"):
        plant_profile_likelihood(plant, data, T_OBS, [K1, K2], grid=[], profile_param=K1, **kw)
    with pytest.raises(TypeError, match="laplace=False"):
        plant_profile_likelihood(
            plant, data, T_OBS, [K1, K2], grid=[0.1], profile_param=K1, laplace=True, **kw
        )
    # A keyword Plant.calibrate does not take is refused up front, not turned
    # into a NaN profile by every inner fit failing (profile_ic is reactor-only).
    with pytest.raises(TypeError, match=r"unexpected keyword argument\(s\) 'profile_ic'"):
        plant_profile_likelihood(
            plant, data, T_OBS, [K1, K2], grid=[0.1], profile_param=K1, profile_ic="tank.A", **kw
        )
    with pytest.raises(TypeError, match=r"'observed_channel'.*Did you mean: observed_channels\?"):
        plant_profile_likelihood(
            plant, data, T_OBS, [K1, K2], grid=[0.1], profile_param=K1, observed_channel=["A"], **kw
        )
    with pytest.raises(TypeError, match=r"anchor in sweep=SweepConfig.*SweepConfig\(anchor=\.\.\.\)"):
        plant_profile_likelihood(
            plant, data, T_OBS, [K1, K2], grid=[0.1], profile_param=K1, anchor=0.1, **kw
        )
    with pytest.raises(ValueError, match=r"n_starts must be >= 1; got 0"):
        plant_profile_likelihood(
            plant,
            data,
            T_OBS,
            [K1, K2],
            grid=[0.1],
            profile_param=K1,
            optimizer=OptimizerConfig(n_starts=0),
            **kw,
        )


def test_forward_matches_jacobian_built_from_a_downstream_unit(net):
    """Observed through the second of two tanks in series -- a unit whose state
    starts past the first's, so the observed rows sit at a nonzero offset in the
    assembled state -- with an explicit ``y0`` and solver options, the forward
    information is the J^T J built by hand from Plant.solve_sensitivity."""
    plant = _two_tank_plant(net)
    y0 = plant.initial_state()
    wrt = [K1, K2]
    t_obs = jnp.linspace(1.0, 10.0, 4)
    sigma = jnp.asarray([0.01, 0.02])
    options = dict(max_steps=8_000)
    fim = plant_fisher_information(
        plant, [("tank2", ["A", "B"])], t_obs, wrt, sigma=sigma, t_span=(0.0, 10.0),
        y0=y0, sensitivity_options=options,
    )
    params = plant.default_parameters()
    _, _, S = plant.solve_sensitivity(
        params, wrt, t_span=(0.0, 10.0), t_eval=t_obs, y0=y0,
        settings=aquakin.plant.PlantSensitivitySettings(**options),
    )
    start = plant._state_layout["tank2"][0]
    assert start == net.n_species
    rows = [start + net.species_index[s] for s in ("A", "B")]
    theta = np.asarray([params[plant.parameter_index(n)] for n in wrt])
    J = (np.asarray(S)[:, rows, :] * theta / np.asarray(sigma)[None, :, None]).reshape(-1, 2)
    assert np.all(np.abs(J).max(axis=0) > 0.0)
    np.testing.assert_allclose(fim.matrix, J.T @ J, rtol=1e-8)


# --- Initial pools: wrt_initial and free_ic ---------------------------------
#
# In the CSTR the initial pools enter linearly: dA/dA0 = exp(-(D + k1) t),
# dB/dB0 = exp(-(D + k2) t) and
# dB/dA0 = k1 / (k2 - k1) * (exp(-(D + k1) t) - exp(-(D + k2) t)).
# The solves run at the default rtol of 1e-6, so they are checked at 1e-4.


def _dpools(t, k1=0.2, k2=0.3):
    """``d(A, B) / d(A0, B0)`` of the tank at times ``t``, shape ``(n_t, 2, 2)``."""
    t = np.asarray(t)
    ea, eb = np.exp(-(DIL + k1) * t), np.exp(-(DIL + k2) * t)
    d = np.zeros((t.shape[0], 2, 2))
    d[:, 0, 0] = ea
    d[:, 1, 0] = k1 / (k2 - k1) * (ea - eb)
    d[:, 1, 1] = eb
    return d


def _with_pools(plant, a0=1.0, b0=0.5):
    """The plant's initial state with the tank's A and B pools set."""
    return plant.state_from_named({"tank": {"A": a0, "B": b0}})


@pytest.mark.parametrize("corrector", ["staggered", "simultaneous"])
def test_solve_sensitivity_initial_state_columns_match_closed_form(plant, corrector):
    """wrt_initial appends dy/dy0 columns after the parameters': each follows
    the closed form, a pool that does not reach a species gives exactly zero,
    and the parameter column alongside them is still dA/dk1."""
    params = plant.default_parameters()
    settings = aquakin.plant.PlantSensitivitySettings(corrector=corrector)
    _, _, S = plant.solve_sensitivity(
        params, [K1], wrt_initial=["tank.A", ("tank", "B")], t_span=(0.0, 20.0),
        t_eval=T_OBS, settings=settings,
    )
    assert S.shape == (T_OBS.shape[0], 4, 3)
    dk1 = np.asarray(jax.vmap(jax.grad(_effluent_A), in_axes=(None, 0))(0.2, T_OBS))
    np.testing.assert_allclose(S[:, 0, 0], dk1, rtol=1e-4)
    np.testing.assert_allclose(S[:, :2, 1:], _dpools(T_OBS), rtol=1e-4, atol=1e-9)
    assert np.all(np.asarray(S[:, 0, 2]) == 0.0)  # B0 never reaches A
    assert np.all(np.asarray(S[:, 2:, 1:]) == 0.0)  # nor D and E


def test_initial_state_column_through_a_downstream_unit_matches_finite_difference(net):
    """A pool of the first of two tanks, seen in the second (a state at a
    nonzero offset), is the central finite difference of plant.solve in y0."""
    plant = _two_tank_plant(net)
    y0 = plant.initial_state()
    slot = plant._state_layout["tank1"][0] + net.species_index["A"]
    t_obs = jnp.linspace(1.0, 10.0, 4)
    _, _, S = plant.solve_sensitivity(
        plant.default_parameters(), [], wrt_initial=["tank1.A"], t_span=(0.0, 10.0),
        t_eval=t_obs, y0=y0, settings=aquakin.plant.PlantSensitivitySettings(rtol=1e-9),
    )
    h = 1e-4  # the pool is 1.0; central differences are exact to O(h^2) here

    def tank2(y_start):
        sol = plant.solve((0.0, 10.0), t_eval=t_obs, y0=y_start, rtol=1e-11)
        return np.asarray(plant.stream(sol, "tank2").C)

    fd = (tank2(y0.at[slot].add(h)) - tank2(y0.at[slot].add(-h))) / (2 * h)
    start = plant._state_layout["tank2"][0]
    assert np.abs(fd[:, :2]).min() > 1e-3  # both A and B in tank2 move
    np.testing.assert_allclose(S[:, start:start + 4, 0], fd, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_free_ic_matches_closed_form(plant, mode):
    """With free_ic the information gains a log-pool column, A0 * dA/dA0 /
    sigma, named ic[0].tank.A and valued at the run's y0."""
    a0 = 1.5
    y0 = _with_pools(plant, a0=a0)
    fim = plant_fisher_information(
        plant, [("tank", ["A"])], T_OBS, [K1], sigma=SIGMA, t_span=(0.0, 20.0),
        y0=y0, free_ic=aquakin.FreeICConfig(["tank.A"]), mode=mode,
    )
    dk1 = np.asarray(jax.vmap(jax.grad(_effluent_A), in_axes=(None, 0, None))(0.2, T_OBS, a0))
    J = np.stack([0.2 * dk1, a0 * _dpools(T_OBS)[:, 0, 0]], axis=1) / SIGMA
    np.testing.assert_allclose(fim.matrix, J.T @ J, rtol=1e-4)
    assert fim.names == [K1, "ic[0].tank.A"]
    assert fim.transforms == ["positive_log", "positive_log"]
    assert fim.values == pytest.approx({K1: 0.2, "ic[0].tank.A": a0})


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_pools_alone_match_closed_form(plant, mode):
    """With no free parameter the information is the log-pool entry alone,
    ``sum (A0 dA/dA0 / sigma)^2``, and a sensor set is ranked by it."""
    kw = dict(t_span=(0.0, 20.0), y0=_with_pools(plant, a0=1.5), mode=mode,
              free_ic=aquakin.FreeICConfig(["tank.A"]))
    fim = plant_fisher_information(plant, [("tank", ["A"])], T_OBS, [], sigma=SIGMA, **kw)
    expected = np.sum((1.5 * _dpools(T_OBS)[:, 0, 0] / SIGMA) ** 2)
    np.testing.assert_allclose(fim.matrix, [[expected]], rtol=1e-4)
    assert fim.names == ["ic[0].tank.A"]
    (score,) = plant_rank_sensor_sets(
        plant, [SensorSet([("tank", ["A"])], sigma=SIGMA)], T_OBS, [], criterion="A", **kw
    )
    assert score.value == pytest.approx(1.0 / expected, rel=1e-4)


def test_plant_fit_and_profile_of_a_pool_alone(plant):
    """``Plant.calibrate`` with no free parameter fits the tank's initial A: the
    effluent is linear in it (:func:`_effluent_A`), so the pool and its standard
    deviation are the linear least-squares ones of the noisy data. The profile
    of ``k1`` over the pool alone re-fits it at each grid point the same way."""
    t = np.asarray(T_OBS)
    noise = SIGMA * np.random.default_rng(0).standard_normal(t.shape)
    obs = np.asarray(_effluent_A(0.2, T_OBS, a0=1.5)) + noise

    def linear(k1):
        e = np.exp(-(DIL + k1) * t)
        base = np.asarray(_effluent_A(k1, T_OBS, a0=0.0))
        a0 = float(e @ (obs - base) / (e @ e))
        return a0, SIGMA / np.sqrt(e @ e), np.sum((base + a0 * e - obs) ** 2) / (2 * SIGMA**2)

    kw = dict(
        target="tank", observed_channels=["A"], y0=plant.initial_state(), t_span=(0.0, 20.0),
        loss="nll", sigma=SIGMA, free_ic=aquakin.FreeICConfig(["tank.A"]),
        optimizer=aquakin.OptimizerConfig(method="gauss_newton", tol=1e-10),
    )
    fit = plant.calibrate(obs, T_OBS, [], laplace=True, **kw)
    a0, sd, _ = linear(0.2)
    assert fit.ic_named[0]["tank.A"] == pytest.approx(a0, rel=1e-4)
    assert fit.ic_named_std[0]["tank.A"] == pytest.approx(sd, rel=1e-3)
    assert fit.params_named == {}

    grid = np.array([0.19, 0.2, 0.21])
    prof = plant_profile_likelihood(plant, obs, T_OBS, [K1], grid=grid, profile_param=K1, **kw)
    want = [linear(k) for k in grid]
    np.testing.assert_allclose([f.ic_named[0]["tank.A"] for f in prof.fits],
                               [w[0] for w in want], rtol=1e-4)
    sse = np.array([w[2] for w in want])
    np.testing.assert_allclose(prof.delta_loss, sse - sse.min(), atol=1e-2)


def test_free_ic_forward_and_reverse_agree_over_two_runs(net, plant):
    """Over two runs each run has its own pools: their columns are blocks no
    other run's rows reach, the rates' information adds, each run's pool block
    is its own design's, and the two modes agree."""
    other = _plant(net, a_in=2.0)
    t2 = jnp.linspace(1.0, 10.0, 5)
    obs = [("tank", ["A", "B"])]
    free_ic = aquakin.FreeICConfig(["tank.A", "tank.B"])
    y0s = [_with_pools(plant), _with_pools(other, a0=0.5, b0=1.0)]
    runs = dict(t_span=[(0.0, 20.0), (0.0, 10.0)], free_ic=free_ic, sigma=0.01)
    fwd = plant_fisher_information([plant, other], obs, [T_OBS, t2], [K1, K2], y0=y0s, **runs)
    rev = plant_fisher_information(
        [plant, other], obs, [T_OBS, t2], [K1, K2], y0=y0s, mode="reverse", **runs
    )
    assert fwd.names == [K1, K2, "ic[0].tank.A", "ic[0].tank.B", "ic[1].tank.A", "ic[1].tank.B"]
    np.testing.assert_allclose(fwd.matrix, rev.matrix, rtol=1e-3)
    assert np.all(fwd.matrix[2:4, 4:] == 0.0)
    one = plant_fisher_information(
        plant, obs, T_OBS, [K1, K2], y0=y0s[0], t_span=(0.0, 20.0), free_ic=free_ic,
        sigma=0.01,
    )
    two = plant_fisher_information(
        other, obs, t2, [K1, K2], y0=y0s[1], t_span=(0.0, 10.0), free_ic=free_ic,
        sigma=0.01,
    )
    np.testing.assert_allclose(fwd.matrix[:2, :2], one.matrix[:2, :2] + two.matrix[:2, :2],
                               rtol=1e-10)
    np.testing.assert_allclose(fwd.matrix[2:4, 2:4], one.matrix[2:, 2:], rtol=1e-10)
    np.testing.assert_allclose(fwd.matrix[4:, 4:], two.matrix[2:, 2:], rtol=1e-10)
    np.testing.assert_allclose(fwd.matrix[:2, 4:], two.matrix[:2, 2:], rtol=1e-10)
    assert fwd.values["ic[1].tank.B"] == pytest.approx(1.0)


def test_free_ic_equals_the_joint_laplace_hessian(plant):
    """At a Plant.calibrate fit with free_ic (loss='nll', Gauss-Newton, the
    joint rate + pool Hessian) the reverse-mode information with the same
    free_ic, at the fitted state, is that Hessian, name for name."""
    obs = [PlantObservable("tank", ("A", "B"))]
    truth = plant.default_parameters()
    y0 = _with_pools(plant)
    sol = plant.solve((0.0, 20.0), t_eval=T_OBS, params=truth, y0=y0)
    data = jnp.stack([plant.stream(sol, "tank").C_named(c) for c in ("A", "B")], axis=1)
    sigma = jnp.asarray([0.01, 0.02])
    free_ic = aquakin.FreeICConfig(["tank.A"])
    result = plant.calibrate(
        data, T_OBS, [K1], observables=obs, t_span=(0.0, 20.0),
        params=truth.at[plant.parameter_index(K1)].set(0.25), y0=y0.at[0].set(1.2),
        free_ic=free_ic, loss="nll", sigma=sigma, priors=None,
        optimizer=OptimizerConfig(max_iter=3),
        laplace=LaplaceConfig(method="gauss_newton", include_ic=True),
    )
    fim = plant_fisher_information(
        plant, obs, T_OBS, [K1], sigma=sigma, t_span=(0.0, 20.0), params=result.params,
        y0=result.C0_fitted[0], free_ic=free_ic, mode="reverse",
    )
    assert fim.names == list(result.joint_names)
    np.testing.assert_allclose(fim.matrix, np.asarray(result.joint_hessian), rtol=1e-8)


def test_free_ic_fixed_total_takes_the_log_ratio_of_the_split(plant):
    """With fixed_total the pools are total * softmax([0, z]): the one
    coordinate z = log(B0 / A0) moves A0 down as it moves B0 up, and its
    column is the closed form chained through that softmax."""
    a0, b0 = 1.0, 0.5
    fim = plant_fisher_information(
        plant, [("tank", ["A", "B"])], T_OBS, [K1], sigma=SIGMA, t_span=(0.0, 20.0),
        y0=_with_pools(plant, a0, b0),
        free_ic=aquakin.FreeICConfig(["tank.A", "tank.B"], fixed_total=True),
    )
    assert fim.names == [K1, "ic[0].tank.B:tank.A"]
    assert fim.values["ic[0].tank.B:tank.A"] == pytest.approx(b0 / a0)
    f = np.array([a0, b0]) / (a0 + b0)
    dc_dz = (a0 + b0) * (np.diag(f) - np.outer(f, f))[:, 1]  # d(A0, B0) / dz
    column = np.einsum("toc,c->to", _dpools(T_OBS), dc_dz).reshape(-1) / SIGMA
    # Where B's two terms nearly cancel an entry is small, so the solve's
    # relative error is measured against the column's scale there.
    np.testing.assert_allclose(fim.jacobian[:, 1], column, rtol=1e-4,
                               atol=1e-4 * np.abs(column).max())


def test_free_ic_prior_adds_precision_on_the_pools_only(plant):
    """free_ic.prior_log_std adds 1 / std^2 on each pool coordinate when
    priors are on, as for the reactor; without priors it adds nothing."""
    kw = dict(sigma=SIGMA, t_span=(0.0, 20.0), y0=_with_pools(plant))
    obs = [("tank", ["A"])]
    free_ic = aquakin.FreeICConfig(["tank.A", "tank.B"], prior_log_std=0.5)
    bare = plant_fisher_information(plant, obs, T_OBS, [K1], free_ic=free_ic, **kw)
    on = plant_fisher_information(
        plant, obs, T_OBS, [K1], free_ic=free_ic, priors=aquakin.PriorConfig(), **kw
    )
    np.testing.assert_allclose(on.matrix - bare.matrix, np.diag([0.0, 4.0, 4.0]), atol=1e-9)
    # B0 does not reach A: alone, the data say nothing about it.
    assert np.all(bare.matrix[2] == 0.0)


def test_free_ic_input_validation(net, plant):
    obs = [("tank", ["A"])]
    kw = dict(sigma=SIGMA, t_span=(0.0, 20.0))
    with pytest.raises(KeyError, match="Unknown unit 'tnk'"):
        plant_fisher_information(plant, obs, T_OBS, [K1], free_ic=aquakin.FreeICConfig(
            ["tnk.A"]), **kw)
    with pytest.raises(KeyError, match="Unknown free_ic species 'Q' in unit 'tank'"):
        plant_fisher_information(plant, obs, T_OBS, [K1], free_ic=aquakin.FreeICConfig(
            ["tank.Q"]), **kw)
    with pytest.raises(ValueError, match=r"run 0: the free_ic pools \['tank.B'\] must be "
                                         "positive in y0"):
        plant_fisher_information(plant, obs, T_OBS, [K1], free_ic=aquakin.FreeICConfig(
            ["tank.B"]), **kw)
    with pytest.raises(ValueError, match="takes no bounds"):
        plant_fisher_information(
            plant, obs, T_OBS, [K1], y0=_with_pools(plant),
            free_ic=aquakin.FreeICConfig(["tank.A", "tank.B"], fixed_total=True,
                                         bounds=(0.1, 10.0)), **kw)
    with pytest.raises(ValueError, match="free_ic species must be distinct"):
        plant_fisher_information(plant, obs, T_OBS, [K1], y0=_with_pools(plant),
                                 free_ic=aquakin.FreeICConfig(["tank.A", ("tank", "A")]), **kw)


def test_rank_with_free_ic_scores_each_set_with_its_pools(plant):
    """With free_ic a set's score is the criterion of its own
    plant_fisher_information with the same pools, and a subset can name a pool."""
    free_ic = aquakin.FreeICConfig(["tank.A", "tank.B"])
    kw = dict(t_span=(0.0, 20.0), y0=_with_pools(plant), free_ic=free_ic)
    cands = [SensorSet([("tank", ["A"])], sigma=0.01), SensorSet([("tank", ["B"])], sigma=0.01)]
    ranked = plant_rank_sensor_sets(plant, cands, T_OBS, [K1], subset=["ic[0].tank.B"], **kw)
    by_index = {c.index: c.value for c in ranked}
    for i, ss in enumerate(cands):
        fim = plant_fisher_information(plant, ss.observables, T_OBS, [K1], sigma=0.01, **kw)
        expected = aquakin.design_criterion(fim, "D", subset=["ic[0].tank.B"])
        assert by_index[i] == pytest.approx(expected, rel=1e-9)
    # Only B sees B0: A alone leaves it undetermined.
    assert [c.index for c in ranked] == [1, 0]


# --- Ranking sensor sets -----------------------------------------------------


def _count_sensitivity_solves(monkeypatch, plant):
    """Wrap ``plant.solve_sensitivity`` to count its calls."""
    calls = []
    original = plant.solve_sensitivity

    def counted(*args, **kw):
        calls.append(1)
        return original(*args, **kw)

    monkeypatch.setattr(plant, "solve_sensitivity", counted)
    return calls


def _criterion_of(plant, observables, sigma, free, criterion="D", **kw):
    """The criterion of one sensor set's information, the independent way."""
    fim = plant_fisher_information(plant, observables, T_OBS, free, sigma=sigma, **kw)
    return aquakin.design_criterion(fim, criterion)


def test_rank_scores_each_set_from_one_shared_solve(plant, monkeypatch):
    """Three candidates are scored from ONE sensitivity solve, and each score
    is the criterion of that set's own plant_fisher_information -- including
    the base's information and a set that names the port two ways."""
    calls = _count_sensitivity_solves(monkeypatch, plant)
    free = [K1, K2]
    base_obs, base_sigma = [("tank", ["A", "B"])], 0.05
    cands = [
        SensorSet([("tank", ["B"])], sigma=0.01),
        SensorSet([("tank.out", ["E", "B"])], sigma=[0.05, 0.03]),
        SensorSet([("tank", ["D"])], sigma=0.01),  # sees only k3: adds nothing
    ]
    ranked = plant_rank_sensor_sets(
        plant,
        cands,
        T_OBS,
        free,
        base=SensorSet(base_obs, sigma=base_sigma),
        t_span=(0.0, 20.0),
    )
    assert len(calls) == 1
    kw = dict(t_span=(0.0, 20.0))
    with_base = [
        ([("tank", ["B"])], [0.01]),
        ([("tank", ["E", "B"])], [0.05, 0.03]),
        ([("tank", ["D"])], [0.01]),
    ]
    expected = [
        _criterion_of(plant, base_obs + obs, [base_sigma] * 2 + sig, free, **kw)
        for obs, sig in with_base
    ]
    base_value = _criterion_of(plant, base_obs, base_sigma, free, **kw)
    by_index = {c.index: c for c in ranked}
    for i, v in enumerate(expected):
        assert by_index[i].value == pytest.approx(v, rel=1e-9)
        assert by_index[i].improvement == pytest.approx(v - base_value, rel=1e-6, abs=1e-9)
    # B (sigma 0.01) beats B (sigma 0.03) beats D, which adds nothing.
    assert [c.index for c in ranked] == [0, 1, 2]
    assert by_index[0].improvement > by_index[1].improvement > 0.0
    assert by_index[2].improvement == pytest.approx(0.0, abs=1e-9)


def test_rank_without_base_and_with_a_smaller_is_better_criterion(plant):
    """Without a base there is no improvement; "A" ranks the smallest summed
    variance first. Alone, a set seeing only A cannot separate k2: singular,
    so it ranks last with an infinite A."""
    cands = [
        SensorSet([("tank", ["A"])], sigma=0.01),
        SensorSet([("tank", ["A", "B"])], sigma=0.01),
    ]
    ranked = plant_rank_sensor_sets(
        plant, cands, T_OBS, [K1, K2], criterion="A", t_span=(0.0, 20.0)
    )
    assert [c.index for c in ranked] == [1, 0]
    assert ranked[1].value == np.inf and all(c.improvement is None for c in ranked)
    expected = _criterion_of(plant, [("tank", ["A", "B"])], 0.01, [K1, K2], "A", t_span=(0.0, 20.0))
    assert ranked[0].value == pytest.approx(expected, rel=1e-9)


def test_rank_scores_a_subset_when_a_set_does_not_see_the_nuisance(plant):
    """A alone does not see k2, which then takes nothing from k1: the set is
    scored on k1 as if k2 were not free, and ranks where that puts it (#2079)."""
    cands = [
        SensorSet([("tank", ["B"])], sigma=0.01),
        SensorSet([("tank", ["A"])], sigma=0.01),
        SensorSet([("tank", ["A"])], sigma=0.02),
    ]
    kw = dict(t_span=(0.0, 20.0))
    ranked = plant_rank_sensor_sets(plant, cands, T_OBS, [K1, K2], subset=[K1], **kw)
    by_index = {c.index: c.value for c in ranked}
    alone = _criterion_of(plant, [("tank", ["A"])], 0.01, [K1], **kw)
    assert by_index[1] == pytest.approx(alone, rel=1e-6)
    assert by_index[2] == pytest.approx(alone - np.log(4.0), rel=1e-6)
    assert [c.index for c in ranked] == sorted(by_index, key=by_index.get, reverse=True)


def test_rank_averages_over_parameter_draws(plant, monkeypatch):
    """With param_draws the score is the mean of the per-draw criteria, one
    sensitivity solve per draw (shared by every candidate)."""
    calls = _count_sensitivity_solves(monkeypatch, plant)
    base = plant.default_parameters()
    idx = plant.parameter_index(K1)
    draws = jnp.stack([base.at[idx].set(0.1), base.at[idx].set(0.4)])
    cands = [SensorSet([("tank", ["A", "B"])], sigma=0.01), SensorSet(["tank"], sigma=0.01)]
    ranked = plant_rank_sensor_sets(
        plant, cands, T_OBS, [K1, K2], param_draws=draws, t_span=(0.0, 20.0)
    )
    assert len(calls) == 2
    expected = np.mean(
        [
            _criterion_of(
                plant, [("tank", ["A", "B"])], 0.01, [K1, K2], params=d, t_span=(0.0, 20.0)
            )
            for d in draws
        ]
    )
    assert {c.index: c.value for c in ranked}[0] == pytest.approx(expected, rel=1e-9)


def test_rank_relative_sigma_mask_subset_and_runs(net, plant):
    """A set's relative sigma, mask and the subset criterion reach the score
    exactly as plant_fisher_information applies them, over a two-run design
    with one plant per run."""
    other = _plant(net, a_in=2.0)
    t2 = jnp.linspace(1.0, 10.0, 5)
    mask = np.ones((T_OBS.shape[0], 1), dtype=bool)
    mask[::2] = False
    ss = SensorSet([("tank", ["B"])], sigma=0.1, relative_sigma=True, sigma_floor=1e-3)
    masked = SensorSet([("tank", ["A"])], sigma=0.01, mask=mask)
    runs = dict(t_span=[(0.0, 20.0), (0.0, 10.0)])
    ranked = plant_rank_sensor_sets(
        [plant, other], [ss], [T_OBS, t2], [K1, K2], subset=[K1], **runs
    )
    fim = plant_fisher_information(
        [plant, other],
        [("tank", ["B"])],
        [T_OBS, t2],
        [K1, K2],
        sigma=0.1,
        relative_sigma=True,
        sigma_floor=1e-3,
        **runs,
    )
    assert ranked[0].value == pytest.approx(
        aquakin.design_criterion(fim, "D", subset=[K1]), rel=1e-9
    )
    # A mask that does not suit the second run's sampling times is rejected.
    with pytest.raises(ValueError, match="sensor set 0, run 1: mask of shape"):
        plant_rank_sensor_sets([plant, other], [masked], [T_OBS, t2], [K1, K2], **runs)


def test_rank_forward_and_reverse_agree(plant):
    cands = [SensorSet([("tank", ["A"])], sigma=0.01), SensorSet([("tank", ["B"])], sigma=0.01)]
    kw = dict(t_span=(0.0, 20.0), base=SensorSet([("tank", ["B"])], sigma=0.05))
    fwd = plant_rank_sensor_sets(plant, cands, T_OBS, [K1, K2], mode="forward", **kw)
    rev = plant_rank_sensor_sets(plant, cands, T_OBS, [K1, K2], mode="reverse", **kw)
    assert [c.index for c in fwd] == [c.index for c in rev]
    for f, r in zip(fwd, rev, strict=True):
        assert f.value == pytest.approx(r.value, rel=1e-3)


def test_rank_maps_each_set_to_its_own_stream(net):
    """On a two-tank chain, sets reading different streams (and one reading
    both, in reverse order) each score as their own plant_fisher_information:
    every stream's channels sit at the right offset in the shared solve."""
    chain = Plant("two_tanks", time_unit="d")
    for name in ("tank1", "tank2"):
        chain.add_unit(
            CSTRUnit(
                name=name,
                model=net,
                volume=V,
                input_port_names=["inlet"],
                conditions={"T": 293.15},
            )
        )
    chain.connect("tank1", "tank2.inlet")
    feed = jnp.asarray([1.0, 0.0, 1.0, 0.0])
    chain.add_influent(
        "feed",
        InfluentSeries(
            t=jnp.asarray([0.0, 100.0]), Q=jnp.asarray([Q, Q]), C=jnp.stack([feed, feed]), model=net
        ),
        to="tank1.inlet",
    )
    obs_sets = [
        [("tank1", ["A", "B"])],
        [("tank2", ["B", "A"])],
        [("tank2", ["D"]), ("tank1", ["B"]), ("tank2", ["A"])],
    ]
    free = [K1, K2]
    sigmas = [[0.01, 0.02], [0.01, 0.02], [0.01, 0.02, 0.03]]
    cands = [SensorSet(o, sigma=sig) for o, sig in zip(obs_sets, sigmas, strict=True)]
    kw = dict(t_span=(0.0, 20.0))
    ranked = plant_rank_sensor_sets(chain, cands, T_OBS, free, **kw)
    by_index = {c.index: c.value for c in ranked}
    for i, (o, c) in enumerate(zip(obs_sets, cands, strict=True)):
        fim = plant_fisher_information(chain, o, T_OBS, free, sigma=c.sigma, **kw)
        assert np.isfinite(by_index[i])
        assert by_index[i] == pytest.approx(aquakin.design_criterion(fim, "D"), rel=1e-9)
    # The two tanks carry different information, so a column mix-up would show.
    assert abs(by_index[0] - by_index[1]) > 1e-3


def test_rank_input_validation(plant):
    ok = [SensorSet([("tank", ["A"])], sigma=0.01)]
    with pytest.raises(ValueError, match="at least one SensorSet"):
        plant_rank_sensor_sets(plant, [], T_OBS, [K1])
    with pytest.raises(ValueError, match="Unknown criterion"):
        plant_rank_sensor_sets(plant, ok, T_OBS, [K1], criterion="Z")
    with pytest.raises(KeyError, match="Unknown subset name"):
        plant_rank_sensor_sets(plant, ok, T_OBS, [K1], subset=[K3])
    with pytest.raises(ValueError, match="param_draws has 2 columns"):
        plant_rank_sensor_sets(plant, ok, T_OBS, [K1], param_draws=jnp.ones((1, 2)))
    with pytest.raises(ValueError, match="sigma_floor must be >= 0"):
        bad = SensorSet([("tank", ["A"])], sigma=0.01, relative_sigma=True, sigma_floor=-1.0)
        plant_rank_sensor_sets(plant, [bad], T_OBS, [K1])
    with pytest.raises(KeyError, match="Unknown observed channel"):
        plant_rank_sensor_sets(plant, [SensorSet([("tank", ["Z"])], sigma=1.0)], T_OBS, [K1])


def test_measured_channels_in_fisher_information_and_ranking(plant):
    """A weighted sum of species (a Measure) and the flow are channels like any
    species: each ranking score is the criterion of that set's own Fisher
    information, and forward and reverse sensitivities agree on a measure."""
    from aquakin.plant import Measure

    total = Measure("A+B", {"A": 1.0, "B": 1.0})
    free = [K1, K2]
    kw = dict(t_span=(0.0, 20.0))
    sets = [
        [("tank", [total])],
        [("tank", ["A", total])],
        [("tank", ["Q", "B"])],
    ]
    cands = [SensorSet(obs, sigma=0.01) for obs in sets]
    ranked = plant_rank_sensor_sets(plant, cands, T_OBS, free, **kw)
    by_index = {c.index: c for c in ranked}
    for i, obs in enumerate(sets):
        assert by_index[i].value == pytest.approx(
            _criterion_of(plant, obs, 0.01, free, **kw), rel=1e-9
        )
    fwd = plant_fisher_information(plant, sets[1], T_OBS, free, sigma=0.01, mode="forward", **kw)
    rev = plant_fisher_information(plant, sets[1], T_OBS, free, sigma=0.01, mode="reverse", **kw)
    # The two modes differentiate slightly different discretizations (as in
    # test_forward_and_reverse_agree).
    np.testing.assert_allclose(fwd.matrix, rev.matrix, rtol=1e-3)
    # The flow of this fixed-flow tank carries no information about the rates.
    flow_only = plant_fisher_information(plant, [("tank", ["Q"])], T_OBS, free, sigma=1.0, **kw)
    np.testing.assert_allclose(flow_only.matrix, 0.0, atol=1e-12)


def test_a_measure_is_the_weighted_sum_of_its_species(plant):
    from aquakin.plant import Measure
    from aquakin.plant.calibrate import _normalize_observables, _resolve_observable_columns
    from aquakin.plant.identifiability import _observed_channels

    params = plant.default_parameters()
    sol = plant.solve(t_span=(0.0, 20.0), t_eval=T_OBS, params=params)
    specs = _normalize_observables(
        [("tank", ["A", "B", Measure("2A-B", {"A": 2.0, "B": -1.0}), "Q"])], None, None
    )
    resolved, n = _resolve_observable_columns(plant, specs)
    obs = np.asarray(_observed_channels(plant, resolved, sol.t, sol.state, params))
    assert n == 4 and obs.shape == (len(T_OBS), 4)
    np.testing.assert_allclose(obs[:, 2], 2 * obs[:, 0] - obs[:, 1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(obs[:, 3], Q, rtol=1e-12)
    np.testing.assert_allclose(
        obs[:, 0], np.asarray(plant.stream(sol, "tank", params).C_named("A")), rtol=1e-10
    )


def test_profile_progress_counts_points_and_a_cancel_is_not_a_gap(plant, monkeypatch):
    """The profile reports each grid point and forwards each inner fit's reports;
    a Cancelled raised at a point ends the sweep instead of becoming a gap."""
    import aquakin.plant.identifiability as ident
    from aquakin import Cancelled, Progress

    idx = plant.parameter_index(K1)

    def fake_calibrate(plant_, observations, t_obs, free, **kw):
        kw["progress"](Progress("fit", 1, None, "start 1 of 1, evaluation 1"))
        return SimpleNamespace(loss=float(kw["params"][idx]) ** 2, params=kw["params"])

    monkeypatch.setattr(ident, "calibrate_plant", fake_calibrate)
    kw = dict(
        grid=[0.1, 0.2, 0.3],
        profile_param=K1,
        observables=[("tank", ["A"])],
        sweep=aquakin.SweepConfig(polish=False),
    )
    seen = []
    plant_profile_likelihood(
        plant, jnp.zeros((T_OBS.shape[0], 1)), T_OBS, [K1, K2], progress=seen.append, **kw
    )
    assert [(p.stage, p.done, p.total) for p in seen[::2]] == [("profile", i, 3) for i in range(3)]
    assert seen[1].message == f"{K1} = 0.2: start 1 of 1, evaluation 1"

    def cancel_second(p):
        if p.done == 1:
            raise Cancelled()

    with pytest.raises(Cancelled):
        plant_profile_likelihood(
            plant, jnp.zeros((T_OBS.shape[0], 1)), T_OBS, [K1, K2], progress=cancel_second, **kw
        )


def test_fisher_and_ranking_report_each_run_and_can_be_cancelled(plant):
    from aquakin import Cancelled

    seen = []
    plant_fisher_information(
        plant, [("tank", ["A"])], T_OBS, [K1], sigma=0.1, t_span=(0.0, 20.0), progress=seen.append
    )
    assert [(p.stage, p.done, p.total) for p in seen] == [("design", 0, 1)]

    def cancel(p):
        raise Cancelled()

    with pytest.raises(Cancelled):
        plant_rank_sensor_sets(
            plant,
            [SensorSet([("tank", ["A"])], sigma=0.1)],
            T_OBS,
            [K1],
            t_span=(0.0, 20.0),
            progress=cancel,
        )


# --- Noise in another unit ---------------------------------------------------


def test_noise_given_in_another_unit_is_converted(net, plant):
    """A NoiseConfig's units convert an absolute sigma, and with a relative
    sigma its floor, into the channel's unit (mol/L here): 10 mmol/L is
    0.01 mol/L, with one unit per channel."""
    obs = [("tank", ["A", "B"])]
    kw = dict(free_params=[K1, K2], t_span=(0.0, 20.0))
    native = plant_fisher_information(plant, obs, T_OBS, sigma=[SIGMA, 0.02], **kw)
    noise = NoiseConfig([10.0, 0.02], units={"A": "mmol/L"})
    declared = plant_fisher_information(plant, obs, T_OBS, sigma=noise, **kw)
    np.testing.assert_allclose(declared.matrix, native.matrix, rtol=1e-12)

    floor = dict(sigma=0.05, relative_sigma=True)
    rel_native = plant_fisher_information(plant, obs, T_OBS, sigma_floor=0.02, **floor, **kw)
    rel = plant_fisher_information(
        plant, obs, T_OBS, sigma=NoiseConfig(**floor, sigma_floor=20.0, units={"A": "mmol/L",
                                                                               "B": "mmol/L"}), **kw
    )
    np.testing.assert_allclose(rel.matrix, rel_native.matrix, rtol=1e-12)
    # The floor binds on B, which starts at zero, so converting it matters.
    unconverted = plant_fisher_information(plant, obs, T_OBS, sigma_floor=20.0, **floor, **kw)
    assert not np.allclose(unconverted.matrix, rel_native.matrix, rtol=1e-3)

    # A sensor set takes the same units; its score is the Fisher information's.
    ss = SensorSet([("tank", ["A"])], sigma=10.0, sigma_units={"A": "mmol/L"})
    ranked = plant_rank_sensor_sets(plant, [ss], T_OBS, [K1], t_span=(0.0, 20.0))
    fim = plant_fisher_information(plant, [("tank", ["A"])], T_OBS, [K1], sigma=SIGMA,
                                   t_span=(0.0, 20.0))
    assert ranked[0].value == pytest.approx(aquakin.design_criterion(fim, "D"), rel=1e-9)


def test_noise_units_are_checked(plant):
    """A unit of another quantity, a channel that is not observed, and noise
    keywords given beside a NoiseConfig are refused."""
    kw = dict(free_params=[K1], t_span=(0.0, 20.0))
    obs = [("tank", ["A"])]
    with pytest.raises(ValueError, match=r"noise units\['A'\]"):
        plant_fisher_information(plant, obs, T_OBS, sigma=NoiseConfig(0.01, units={"A": "1/d"}),
                                 **kw)
    with pytest.raises(ValueError, match=r"noise units names \['B'\], which are not observed"):
        plant_fisher_information(plant, obs, T_OBS, sigma=NoiseConfig(0.01, units={"B": "mg/L"}),
                                 **kw)
    with pytest.raises(ValueError, match="give relative_sigma and sigma_floor in it"):
        plant_fisher_information(plant, obs, T_OBS, sigma=NoiseConfig(0.01), relative_sigma=True,
                                 **kw)
    with pytest.raises(ValueError, match="sigma_floor must be >= 0"):
        plant_fisher_information(plant, obs, T_OBS,
                                 sigma=NoiseConfig(0.01, relative_sigma=True, sigma_floor=-1.0),
                                 **kw)
    bad = SensorSet(obs, sigma=0.01, sigma_units={"A": "1/d"})
    with pytest.raises(ValueError, match=r"sensor set 0: sigma_units\['A'\]"):
        plant_rank_sensor_sets(plant, [bad], T_OBS, [K1], t_span=(0.0, 20.0))
