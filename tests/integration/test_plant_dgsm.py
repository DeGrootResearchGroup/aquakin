"""Plant DGSM screens on the single-CSTR plant: the fast-tier check of
``Plant.steady_state_dgsm`` and ``Plant.dynamic_dgsm``.

The BSM1 versions of these checks (``test_steady_state.py``,
``test_dynamic_sensitivity.py``) are ``slow``, so on a normal PR nothing else
runs either screen. The plant here has closed forms for both outputs, so each
screen is checked against the generic :func:`aquakin.dgsm` applied to the closed
form with the same Sobol seed: the same sample points and the same bound formula,
with the plant's solve and sensitivity replaced by exact values.

The tank is ``dA/dt = 0.1 (1 - A) - k A`` with ``A(0) = 1``, so

- at steady state ``A* = 0.1 / (0.1 + k)``;
- at time ``t``, ``A(t) = A* + (1 - A*) exp(-(0.1 + k) t)``.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import norm, qmc

import aquakin

K = "simple_decay.A_to_B.k"
RANGES = np.array([[0.05, 0.2]])
T_END = 20.0


def _steady_A(x):
    return 0.1 / (0.1 + x[0])


def _A_at_end(x):
    a_star = _steady_A(x)
    return a_star + (1.0 - a_star) * jnp.exp(-(0.1 + x[0]) * T_END)


def _reference(fn, n_samples):
    return aquakin.dgsm(fn, RANGES, input_names=[K], n_samples=n_samples, seed=0).ranked()[0][1]


# A Gaussian-prior screen reads RANGES as the +/-2 sigma band of log k, centred
# on the log of the nominal k = 0.1 (a positive rate's calibration transform).
NOMINAL_K = 0.1
SIGMA_LOG_K = float(np.log(RANGES[0, 1] / RANGES[0, 0]) / 4.0)


LOG_NORMAL_K = aquakin.InputDistribution("normal", transforms=["positive_log"])


def _normal_reference(fn, n_samples):
    """The Gaussian-prior DGSM bound of ``fn``, written out from its definition:
    ``E[(dg/dz)^2] sigma_z^2 / Var(g)`` with ``z = log k`` drawn from the same
    scrambled-Sobol points, mapped through the normal quantile function."""
    u = qmc.Sobol(d=1, scramble=True, rng=0).random_base2(int(np.log2(n_samples)))[:, 0]
    z = np.log(NOMINAL_K) + SIGMA_LOG_K * norm.ppf(u)

    def g_of_z(zz):
        return fn(jnp.exp(jnp.atleast_1d(zz)))

    g = np.array([float(g_of_z(zi)) for zi in z])
    dg_dz = np.array([float(jax.grad(g_of_z)(zi)) for zi in z])
    return float(np.mean(dg_dz**2) * SIGMA_LOG_K**2 / np.var(g))


def test_steady_state_dgsm_matches_the_closed_form(make_cstr_plant):
    """The steady-state screen gives the Sobol total-index bound of the closed
    form, and its convergence study re-aggregates each prefix of the samples to
    the bound a screen of that many samples gives. The tolerance is two decades
    above the steady-state solve's ``tol = 1e-6`` (measured: 5e-6)."""
    plant = make_cstr_plant()
    res = plant.steady_state_dgsm(
        RANGES,
        output_fn=lambda y: jnp.array([plant.states_by_unit(y)["tank"][0]]),
        output_names=["A"],
        wrt=[K],
        n_samples=16,
        seed=0,
    )
    assert res.n_samples == 16 and res.sobol_total_bound.shape == (1, 1)
    assert res.ranked("A")[0] == (K, pytest.approx(_reference(_steady_A, 16), rel=1e-4))

    counts, bound, std_error = res.convergence(counts=[4, 8, 16])
    assert list(np.asarray(counts)) == [4, 8, 16]
    for n, b in zip([4, 8, 16], np.asarray(bound)[:, 0, 0], strict=True):
        assert b == pytest.approx(_reference(_steady_A, n), rel=1e-4), n
    assert np.all(np.asarray(std_error) > 0)


@pytest.mark.parametrize("converges", [False, True])
def test_a_screen_counts_its_unconverged_samples_in_one_warning(make_cstr_plant, converges):
    """One warning for the screen, not one per sample, and none when all converge."""
    from aquakin.plant.steady_report import SteadyStateWarning

    plant = make_cstr_plant()
    stop_short = {} if converges else {"max_iter": 1, "fallback": False, "continuation": False}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = plant.steady_state_dgsm(
            RANGES,
            output_fn=lambda y: jnp.array([plant.states_by_unit(y)["tank"][0]]),
            wrt=[K],
            n_samples=4,
            seed=0,
            **stop_short,
        )
    said = [w for w in caught if issubclass(w.category, SteadyStateWarning)]
    assert np.all(np.asarray(res.converged) == converges)
    assert len(said) == (0 if converges else 1)
    if said:
        assert "the steady state of 4 of 4 samples did not converge" in str(said[0].message)
        assert said[0].filename == __file__


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_dynamic_dgsm_matches_the_closed_form(make_cstr_plant, mode):
    """The transient screen gives the bound of the closed-form ``A(t_end)``, and
    its convergence study does the same for each prefix, in both AD directions:
    forward (the augmented variational solve) and reverse (the stable discrete
    adjoint, the route the BSM1 ``heavy`` test checks at full scale). The
    tolerance is a decade above the solve's ``rtol = 1e-6`` (measured: 2e-7)."""
    plant = make_cstr_plant()
    res = plant.dynamic_dgsm(
        RANGES,
        output_fn=lambda sol: jnp.array([sol.C_named("tank", "A")[-1]]),
        t_span=(0.0, T_END),
        t_eval=jnp.linspace(0.0, T_END, 5),
        wrt=[K],
        n_samples=16,
        seed=0,
        mode=mode,
    )
    assert int(res.n_valid[0]) == 16
    assert res.ranked(0)[0] == (K, pytest.approx(_reference(_A_at_end, 16), rel=1e-5))

    counts, bound, _ = res.convergence(counts=[8, 16])
    for n, b in zip([8, 16], np.asarray(bound)[:, 0, 0], strict=True):
        assert b == pytest.approx(_reference(_A_at_end, n), rel=1e-5), n


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_dynamic_dgsm_stops_at_max_steps(make_cstr_plant, mode):
    """``max_steps`` bounds the screen's solves in both AD directions: a budget
    far too small for the run stops it with the step-budget error rather than
    completing every sample."""
    plant = make_cstr_plant()
    with pytest.raises(RuntimeError, match=r"step budget \(max_steps=2\)"):
        plant.dynamic_dgsm(
            RANGES,
            output_fn=lambda sol: jnp.array([sol.C_named("tank", "A")[-1]]),
            t_span=(0.0, T_END),
            t_eval=jnp.linspace(0.0, T_END, 5),
            wrt=[K],
            n_samples=2,
            seed=0,
            mode=mode,
            max_steps=2,
        )


def test_reverse_dynamic_dgsm_traces_the_solve_once_for_every_sample(make_cstr_plant):
    """A reverse-mode screen traces its differentiated solve once and reuses the
    compiled program at every sample: ``output_fn``, which runs each time the
    solve is traced, runs as often in a screen of eight samples as in one of two.
    Differentiating each sample separately traced the whole solve and its
    adjoint again per sample (about 3.6 s each here), so the count grew with the
    samples."""
    plant = make_cstr_plant()
    traces = []

    def output_fn(sol):
        traces.append(1)
        return jnp.array([sol.C_named("tank", "A")[-1]])

    def screen(n):
        before = len(traces)
        plant.dynamic_dgsm(
            RANGES,
            output_fn=output_fn,
            t_span=(0.0, T_END),
            t_eval=jnp.linspace(0.0, T_END, 5),
            wrt=[K],
            n_samples=n,
            seed=0,
            mode="reverse",
        )
        return len(traces) - before

    two = screen(2)
    assert two > 0
    assert screen(8) == two


@pytest.mark.parametrize("screen", ["steady", "dynamic"])
def test_gaussian_prior_screen_matches_the_closed_form(make_cstr_plant, screen):
    """With ``InputDistribution("normal")`` both screens sample log k from its Gaussian
    prior, read each sensitivity in log space and bound the Sobol index with
    ``sigma^2``: the bound of the closed form computed by hand from those
    definitions. The convergence study re-aggregates on the same constant, so
    its full-sample prefix is the headline bound. Tolerances as in the uniform
    tests above."""
    plant = make_cstr_plant()
    common = dict(
        wrt=[K], n_samples=16, seed=0, inputs=LOG_NORMAL_K
    )
    if screen == "steady":
        res = plant.steady_state_dgsm(
            RANGES,
            output_fn=lambda y: jnp.array([plant.states_by_unit(y)["tank"][0]]),
            **common,
        )
        expected, rel = _normal_reference(_steady_A, 16), 1e-4
    else:
        res = plant.dynamic_dgsm(
            RANGES,
            output_fn=lambda sol: jnp.array([sol.C_named("tank", "A")[-1]]),
            t_span=(0.0, T_END),
            t_eval=jnp.linspace(0.0, T_END, 5),
            mode="forward",
            **common,
        )
        expected, rel = _normal_reference(_A_at_end, 16), 1e-5
    assert np.asarray(res.poincare) == pytest.approx([SIGMA_LOG_K**2], rel=1e-12)
    assert res.ranked(0)[0] == (K, pytest.approx(expected, rel=rel))
    # The uniform screen of the same box gives a different number, so the
    # comparison above can tell the two input distributions apart.
    assert expected != pytest.approx(
        _reference(_steady_A if screen == "steady" else _A_at_end, 16), rel=0.05
    )

    _, bound, _ = res.convergence(counts=[16])
    assert float(np.asarray(bound)[0, 0, 0]) == pytest.approx(expected, rel=rel)


def test_reactor_dgsm_gaussian_inputs_match_the_plant_screens_reference():
    """``aquakin.dgsm`` with ``InputDistribution("normal")`` gives the bound the
    plant screens are held to above: the same reference, written out from the
    definition. The range has no nominal value here, so the prior is centred on
    the transform-space midpoint, which for ``RANGES`` is ``log 0.1``, the
    plant's nominal. A vector-valued ``fn`` gives each output its own bound."""
    res = aquakin.dgsm(
        _A_at_end, RANGES, input_names=[K], n_samples=16, seed=0, inputs=LOG_NORMAL_K
    )
    expected = _normal_reference(_A_at_end, 16)
    assert res.ranked()[0] == (K, pytest.approx(expected, rel=1e-10))
    assert np.asarray(res.poincare) == pytest.approx([SIGMA_LOG_K**2], rel=1e-12)

    both = aquakin.dgsm(
        lambda x: jnp.stack([_A_at_end(x), _steady_A(x)]),
        RANGES,
        input_names=[K],
        n_samples=16,
        seed=0,
        inputs=LOG_NORMAL_K,
    )
    assert both[0].ranked()[0][1] == pytest.approx(expected, rel=1e-10)
    assert both[1].ranked()[0][1] == pytest.approx(_normal_reference(_steady_A, 16), rel=1e-10)


def test_plant_screen_deprecated_input_keywords(make_cstr_plant):
    """``input_dist=`` / ``input_transforms=`` still work with a
    ``FutureWarning`` whose advice, followed, gives the same screen; given
    together with ``inputs=`` they are refused."""
    plant = make_cstr_plant()
    kw = dict(
        output_fn=lambda y: jnp.array([plant.states_by_unit(y)["tank"][0]]),
        wrt=[K],
        n_samples=8,
        seed=0,
    )
    with pytest.warns(FutureWarning, match=r"pass inputs=aquakin.InputDistribution\('normal'"):
        old = plant.steady_state_dgsm(
            RANGES, input_dist="normal", input_transforms=["positive_log"], **kw
        )
    new = plant.steady_state_dgsm(RANGES, inputs=LOG_NORMAL_K, **kw)
    np.testing.assert_array_equal(
        np.asarray(old.sobol_total_bound), np.asarray(new.sobol_total_bound)
    )
    with pytest.raises(TypeError, match="takes inputs= or the deprecated input_dist="):
        plant.steady_state_dgsm(RANGES, inputs=LOG_NORMAL_K, input_dist="normal", **kw)
