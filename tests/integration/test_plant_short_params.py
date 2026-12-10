"""Plant analyses given a parameter vector shorter than ``parameter_names()``.

A kinetic-only vector (the model parameters without the flow setpoints after
them) is accepted by every plant solve, which pads it with the setpoints'
defaults. The sensitivity and identifiability entry points must read the same
padded vector: a parameter named past the end of the short vector, a flow
setpoint, must give the sensitivity to that setpoint, not to the last kinetic
parameter.

The plant is two equal tanks of ``A -> B`` (rate ``k [A]``) in series, with a
pumped recycle ``Qr`` from the second tank's outlet back to the first tank's
inlet. At steady state, with feed ``Q`` of ``A = 1``, ``Qt = Q + Qr`` and
``a = Qt + k V``::

    A2 = Q Qt / (a**2 - Qr Qt)

With ``Q = 10``, ``V = 100``, ``k = 0.1`` and ``Qr = 5`` this is
``A2 = 3/11``, ``dA2/dQr = 10/3025`` and ``dA2/dk = -150 * 5000 / 550**2``.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import (
    CSTRUnit,
    Plant,
    SensorSet,
    plant_fisher_information,
    plant_profile_likelihood,
    plant_rank_sensor_sets,
)
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.mixer import MixerUnit, SetpointSplitter

Q, V, K, QR = 10.0, 100.0, 0.1, 5.0
K_NAME = "simple_decay.A_to_B.k"
QR_NAME = "split.recycle"


def _a2(k, qr):
    """The closed-form steady ``A`` of the second tank."""
    qt = Q + qr
    a = qt + k * V
    return Q * qt / (a**2 - qr * qt)


@pytest.fixture(scope="module")
def plant(simple_model):
    """The two-tank recycle plant (see the module docstring)."""
    p = Plant("recycle_pair", time_unit="s")
    p.add_unit(MixerUnit(name="mix", input_port_names=["fresh", "recycle"], model=simple_model))
    for name in ("tank1", "tank2"):
        p.add_unit(
            CSTRUnit(
                name=name,
                model=simple_model,
                volume=V,
                input_port_names=["inlet"],
                conditions={"T": 293.15},
            )
        )
    p.add_unit(
        SetpointSplitter(
            name="split",
            model=simple_model,
            output_port_flows={"recycle": QR},
            remainder_port="out",
        )
    )
    p.connect("mix", "tank1")
    p.connect("tank1", "tank2")
    p.connect("tank2", "split")
    p.connect("split.recycle", "mix.recycle")
    p.add_influent(
        "feed",
        InfluentSeries(
            t=jnp.asarray([0.0, 1000.0]),
            Q=jnp.asarray([Q, Q]),
            C=jnp.asarray([[1.0, 0.0], [1.0, 0.0]]),
            model=simple_model,
        ),
        to="mix.fresh",
    )
    return p


@pytest.fixture(scope="module")
def vectors(plant):
    """``(short, full)``: the kinetic-only vector and the full plant vector."""
    full = plant.default_parameters()
    assert plant.parameter_names() == [K_NAME, "tank1.T", "tank2.T", QR_NAME]
    return full[:1], full


def _tank2_a(plant):
    """The output map: ``A`` in the second tank, from the flat state."""

    def out(y):
        return plant.states_by_unit(y)["tank2"][0]

    return out


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_steady_state_sensitivity_short_params_is_the_setpoint_sensitivity(plant, vectors, mode):
    """A short vector gives the same sensitivity as the full one, and both
    equal the closed form, for the flow setpoint named past its end."""
    short, full = vectors
    state = plant.steady_state(full).state
    assert float(_tank2_a(plant)(state)) == pytest.approx(_a2(K, QR), rel=1e-8)
    kw = dict(state=state, output_fn=_tank2_a(plant), wrt=[QR_NAME, K_NAME], mode=mode)
    s_short = np.asarray(plant.steady_state_sensitivity(short, **kw))
    s_full = np.asarray(plant.steady_state_sensitivity(full, **kw))
    expected = [[10.0 / 3025.0, -150.0 * 5000.0 / 550.0**2]]
    np.testing.assert_allclose(s_full, expected, rtol=1e-8)
    np.testing.assert_allclose(s_short, s_full, rtol=1e-12)
    e_short = plant.steady_state_sensitivity(short, elasticity=True, **kw)
    np.testing.assert_allclose(
        np.asarray(e_short), s_full * np.asarray([QR, K]) / _a2(K, QR), rtol=1e-8
    )


def test_steady_state_sensitivity_short_params_default_wrt_is_the_given_entries(plant, vectors):
    """With ``wrt`` omitted, the columns are the entries of the vector passed."""
    short, full = vectors
    state = plant.steady_state(full).state
    s = plant.steady_state_sensitivity(short, state=state, output_fn=_tank2_a(plant))
    assert s.shape == (1, 1)
    np.testing.assert_allclose(np.asarray(s), [[-150.0 * 5000.0 / 550.0**2]], rtol=1e-8)


def test_dynamic_sensitivity_short_params_differentiates_the_setpoint(plant, vectors, monkeypatch):
    """Reverse mode differentiates the padded vector: with ``solve`` stubbed to
    return ``2 * Qr``, the sensitivity to the setpoint named past the end of
    the short vector is 2, and its elasticity ``2 Qr / (2 Qr)`` is 1."""
    short, _ = vectors
    idx = plant.parameter_index(QR_NAME)
    seen = []

    def fake_solve(t_span, t_eval=None, params=None, y0=None, **kw):
        seen.append(int(params.shape[0]))
        return 2.0 * params[idx]

    monkeypatch.setattr(plant, "solve", fake_solve)
    kw = dict(output_fn=lambda v: v, t_span=(0.0, 1.0), wrt=[QR_NAME], mode="reverse")
    assert float(plant.dynamic_sensitivity(short, **kw)[0, 0]) == pytest.approx(2.0, rel=1e-12)
    e = plant.dynamic_sensitivity(short, elasticity=True, **kw)
    assert float(e[0, 0]) == pytest.approx(1.0, rel=1e-12)
    assert set(seen) == {4}  # k, the two tanks' T, the recycle


@pytest.mark.slow
def test_dynamic_sensitivity_short_params_is_the_setpoint_sensitivity(plant, vectors):
    """Reverse mode through the real solve: short vector = full vector, both
    equal to a central finite difference of the solve in the recycle setpoint."""
    short, full = vectors
    t_span = (0.0, 20.0)

    def out(sol):
        return sol.C_named("tank2", "A")[-1]

    kw = dict(output_fn=out, t_span=t_span, wrt=[QR_NAME], mode="reverse")
    s_short = float(plant.dynamic_sensitivity(short, **kw)[0, 0])
    s_full = float(plant.dynamic_sensitivity(full, **kw)[0, 0])

    h = 1e-3
    idx = plant.parameter_index(QR_NAME)

    def g(qr):
        return float(out(plant.solve(t_span, params=full.at[idx].set(qr), rtol=1e-10)))

    fd = (g(QR + h) - g(QR - h)) / (2 * h)
    # The adaptive solve's rtol (1e-6 default) bounds the FD agreement.
    assert s_full == pytest.approx(fd, rel=1e-4, abs=0)
    assert s_short == pytest.approx(s_full, rel=1e-12, abs=0)


_FISHER_KW = dict(
    observables=[("tank2", ["A"])],
    t_obs=jnp.linspace(2.0, 20.0, 5),
    free_params=[QR_NAME, K_NAME],
    sigma=0.01,
    t_span=(0.0, 20.0),
    mode="reverse",
)


def test_fisher_information_short_params_reads_the_padded_vector(plant, vectors, monkeypatch):
    """With the per-run sensitivity stubbed to ``dy/dtheta_j = theta_j`` at
    every sample, the Fisher matrix at the short vector is the closed form
    ``n_t theta theta^T / sigma^2`` of the padded values (both transforms are
    ``none``)."""
    import aquakin.plant.identifiability as ident

    short, _ = vectors

    def fake_sensitivity(plant_, run, resolved, p, free_idx, integrator, diff, options):
        n_t = run["t_obs"].shape[0]
        return jnp.ones((n_t, 1)), jnp.broadcast_to(p[free_idx], (n_t, 1, free_idx.shape[0]))

    monkeypatch.setattr(ident, "_reverse_sensitivity", fake_sensitivity)
    fim = plant_fisher_information(plant, params=short, **_FISHER_KW)
    theta = np.asarray([QR, K])
    np.testing.assert_allclose(fim.matrix, 5 * np.outer(theta, theta) / 0.01**2, rtol=1e-12)
    assert fim.values == pytest.approx({QR_NAME: QR, K_NAME: K}, rel=1e-12)


@pytest.mark.slow
def test_fisher_information_short_params_matches_full(plant, vectors):
    """The plant Fisher information at a short vector equals the full one's
    when a free parameter is the flow setpoint past its end (real solves)."""
    short, full = vectors
    f_short = plant_fisher_information(plant, params=short, **_FISHER_KW)
    f_full = plant_fisher_information(plant, params=full, **_FISHER_KW)
    np.testing.assert_allclose(f_short.matrix, f_full.matrix, rtol=1e-12)
    assert f_short.values == pytest.approx({QR_NAME: QR, K_NAME: K}, rel=1e-12)


class _Stop(Exception):
    """Raised by a stub to end a call once it has recorded its input."""


def test_rank_sensor_sets_pads_short_param_draws(plant, vectors, monkeypatch):
    """Short parameter draws are padded like a short ``params``: the draw
    reaching the sensitivity carries the setpoint's default after it."""
    import aquakin.plant.identifiability as ident

    short, full = vectors
    seen = []

    def fake_sensitivity(plant_, run, resolved, p, *args):
        seen.append(np.asarray(p))
        raise _Stop("input recorded")

    monkeypatch.setattr(ident, "_reverse_sensitivity", fake_sensitivity)
    draws = jnp.asarray([[0.2]])
    with pytest.raises(_Stop, match="input recorded"):
        plant_rank_sensor_sets(
            plant,
            [SensorSet([("tank2", ["A"])], sigma=0.01)],
            _FISHER_KW["t_obs"],
            [QR_NAME, K_NAME],
            params=short,
            param_draws=draws,
            t_span=(0.0, 20.0),
            mode="reverse",
        )
    np.testing.assert_array_equal(seen[0], [0.2, 293.15, 293.15, QR])


def test_profile_short_params_pins_the_setpoint(plant, vectors, monkeypatch):
    """Profiling the flow setpoint from a short vector pins it at each grid
    value (with Plant.calibrate stubbed to record what it is given)."""
    from types import SimpleNamespace

    import aquakin.plant.identifiability as ident

    short, _ = vectors
    idx = plant.parameter_index(QR_NAME)
    pinned = []

    def fake_calibrate(plant_, observations, t_obs, free, **kw):
        p = kw["params"]
        pinned.append((int(p.shape[0]), float(p[idx])))
        return SimpleNamespace(loss=(float(p[idx]) - 5.0) ** 2, params=p, C0_fitted=None)

    monkeypatch.setattr(ident, "calibrate_plant", fake_calibrate)
    plant_profile_likelihood(
        plant,
        jnp.zeros((3, 1)),
        jnp.asarray([1.0, 2.0, 3.0]),
        [QR_NAME, K_NAME],
        grid=[4.0, 5.0, 6.0],
        profile_param=QR_NAME,
        params=short,
        observables=[("tank2", ["A"])],
        optimizer=aquakin.OptimizerConfig(n_starts=1),
        sweep=aquakin.SweepConfig(polish=False),
    )
    assert sorted(pinned) == [(4, 4.0), (4, 5.0), (4, 6.0)]
