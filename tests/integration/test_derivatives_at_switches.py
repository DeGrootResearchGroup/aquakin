"""Plant sensitivities where a state is held or a unit changes phase (#2074)."""

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import CSTRUnit, InterfaceSettling, PlantSensitivitySettings, StorageTank
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.plant import Plant
from aquakin.plant.sbr import SBRPhase

K = "simple_decay.A_to_B.k"
FEED, TAU = 8.0, 20.0  # inlet A, and the tank's retention time V/Q

# A state held at the steady state.


@pytest.fixture(scope="module")
def make_storage_plant(simple_model):
    """``make(initial_fraction, output_flow)``: a tank of first-order decay feeding
    10 m3/s to a storage tank. With no release the storage ends full and bypassing,
    from below or above its full level (0.9), and nothing then sets its contents."""

    def make(initial_fraction=0.95, output_flow=0.0):
        plant = Plant("stored", time_unit="s")
        plant.add_unit(CSTRUnit("tank", simple_model, volume=200.0, input_port_names=["in"],
                                conditions=simple_model.condition_defaults()))
        plant.add_unit(StorageTank("store", simple_model, volume=100.0,
                                   initial_fraction=initial_fraction, output_flow=output_flow))
        plant.add_influent("feed", InfluentSeries.constant(simple_model, {"A": FEED}, Q=10.0),
                           to="tank.in")
        plant.connect("tank", "store")
        return plant

    return make


@pytest.fixture(scope="module")
def full_storage(make_storage_plant):
    return make_storage_plant()


def tank_a_slope(k):
    """``dA/dk`` of ``A = FEED / (1 + k TAU)`` in the tank."""
    return -FEED * TAU / (1 + k * TAU) ** 2


@pytest.mark.parametrize("initial_fraction", [0.3, 0.95])
@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_a_held_state_leaves_the_other_sensitivities_right(
    make_storage_plant, mode, initial_fraction
):
    """The tank's own closed form, for the rate constant and a scale on the load, with
    the storage filled from below and from above its full level. Every entry was NaN."""
    plant = make_storage_plant(initial_fraction)
    k = float(plant.default_parameters()[plant.parameter_index(K)])
    load = {"kind": "influent_concentration", "port": "feed", "species": "A"}
    got = plant.steady_state_sensitivity(
        output_fn=lambda y: y[:1], wrt=[K], operating=[load], mode=mode
    )
    exact = [tank_a_slope(k), FEED / (1 + k * TAU)]
    np.testing.assert_allclose(np.asarray(got)[0], exact, rtol=1e-6)


def test_a_storage_tank_that_releases_its_feed_follows_the_tank(make_storage_plant, recwarn):
    """The other side of the switch: released as fast as it is fed, the storage holds
    nothing back, its contents follow the tank's, and nothing is said to be held."""
    plant = make_storage_plant(0.5, output_flow=12.0)
    k = float(plant.default_parameters()[plant.parameter_index(K)])
    a = plant.state_names()["store"].index("A")
    got = plant.steady_state_sensitivity(
        output_fn=lambda y: jnp.array([y[0], plant.states_by_unit(y)["store"][a]]), wrt=[K]
    )
    np.testing.assert_allclose(np.asarray(got)[:, 0], tank_a_slope(k), rtol=1e-6)
    assert not [w for w in recwarn if "steady_state_sensitivity" in str(w.message)]


def test_an_output_that_reads_a_held_state_is_named(full_storage):
    """Its own part is 0, as in the gradient of ``steady_state``, and it says so; the
    outputs beside it are right."""
    plant = full_storage
    k = float(plant.default_parameters()[plant.parameter_index(K)])
    with pytest.warns(UserWarning, match="read 'store.A', which nothing at the steady state"):
        got = plant.steady_state_sensitivity(
            output_fn=lambda y: jnp.array([plant.states_by_unit(y)["store"][0], y[0]]), wrt=[K]
        )
    np.testing.assert_allclose(np.asarray(got)[:, 0], [0.0, tank_a_slope(k)], rtol=1e-6)


def test_a_long_list_of_held_states_is_cut(simple_model, make_storage_plant):
    """Three full tanks in a row hold six concentrations: five are named."""
    plant = make_storage_plant()
    for name, source in (("second", "store.bypass"), ("third", "second.bypass")):
        plant.add_unit(StorageTank(name, simple_model, volume=100.0, initial_fraction=0.95))
        plant.connect(source, f"{name}.in")
    with pytest.warns(UserWarning, match=r"'store\.A'.*'third\.A' and 1 more, which nothing"):
        plant.steady_state_sensitivity(wrt=[K])


def test_the_returned_jacobian_is_the_plants_own(full_storage):
    """``return_jacobian`` gives ``dF/dy`` itself, a held state's zero row included."""
    plant = full_storage
    _, J = plant.steady_state_sensitivity(
        output_fn=lambda y: y[:1], wrt=[K], return_jacobian=True
    )
    rows = np.flatnonzero(~np.asarray(J).any(axis=1))
    names = [f"{u}.{n}" for u, entries in plant.state_names().items() for n in entries]
    assert [names[i] for i in rows] == ["store.A", "store.B"]


def test_a_screen_keeps_its_samples_where_a_state_is_held(full_storage):
    """``steady_state_dgsm`` judges a sample by the conditioning of the states that are
    not held: every one was dropped as singular, or its derivative was NaN."""
    k = float(full_storage.default_parameters()[full_storage.parameter_index(K)])
    ranges = np.array([[0.5 * k, 1.5 * k]])
    res = full_storage.steady_state_dgsm(
        ranges, output_fn=lambda y: y[:1], wrt=[K], n_samples=4, cond_factor=1e2, seed=0
    )
    np.testing.assert_array_equal(np.asarray(res.n_valid), 4)
    a = np.asarray(res.outputs)[:, 0]  # = FEED / (1 + k TAU), so dA/dk = -TAU A^2 / FEED
    np.testing.assert_allclose(
        np.asarray(res.grad_sq)[:, 0, 0], (TAU * a**2 / FEED) ** 2, rtol=1e-6
    )


# A unit that changes phase.

CORRECTORS = ("staggered", "simultaneous")


def quiet_cycle(react, scale=1.0):
    """A cycle that fills, stirs for ``react`` with nothing moving, settles, decants for
    5 ``scale`` and idles."""
    return [
        SBRPhase("fill", 5.0 * scale, feed=True),
        SBRPhase("react", react, mixed=True),
        SBRPhase("settle", 40.0 * scale, settle=True),
        SBRPhase("decant", 5.0 * scale, decant=True),
        SBRPhase("idle", 2.0 * scale),
    ]


@pytest.mark.parametrize("corrector", CORRECTORS)
def test_forward_sensitivity_takes_every_decant(make_small_sbr_plant, corrector):
    """A tank of 50 m3 fed 40 m3 and decanted 40 m3 a cycle, at 8 m3/s for 5 s. The volume
    and its derivative by the decant's flow (minus the time decanted) are read before,
    during and after two decants. The solve stepped over the first: 90 m3 for 50, and
    a derivative of 0 for -5."""
    cycle = 1440.0
    plant = make_small_sbr_plant(
        "storage", Q=40.0 / cycle, phases=quiet_cycle(1388.0), storage_volume=100.0,
        feed_flow=8.0, decant_flow=8.0,
    )
    before, during, after = 1430.0, 1435.5, 1439.0  # the decant is from 1433 to 1438
    t_eval = jnp.array([before, during, after, cycle + before, cycle + during, cycle + after])
    _, ys, S = plant.solve_sensitivity(
        None, ["sbr.decant_flow"], t_span=(0.0, 2 * cycle), t_eval=t_eval,
        settings=PlantSensitivitySettings(rtol=1e-6, corrector=corrector),
    )
    volume = plant.state_names()["sbr"].index("V")
    np.testing.assert_allclose(ys[:, volume], [90.0, 70.0, 50.0] * 2, rtol=1e-5)
    np.testing.assert_allclose(
        S[:, volume, 0], [0.0, -2.5, -5.0, -5.0, -7.5, -10.0], rtol=1e-5, atol=1e-5
    )


@pytest.fixture(scope="module")
def refilled(make_small_sbr_plant):
    """A plant whose substrate is used up in a long react phase and partly brought back by
    a short second fill, with two times (the end of the first fill, and in the decant after
    the second), the substrate then, and its finite difference by the rate constant."""
    phases = [
        SBRPhase("fill", 5.0, feed=True),
        SBRPhase("react", 3e4, mixed=True),
        SBRPhase("refill", 0.2, feed=True),
        SBRPhase("decant", 6.0, decant=True),
        SBRPhase("idle", 1.0),
    ]
    plant = make_small_sbr_plant(
        "storage", Q=1e-3, phases=phases, storage_volume=200.0, decant_flow=1.0
    )
    params, times = plant.default_parameters(), jnp.array([5.0, 30007.2])
    k = plant.parameter_index("sbr_decay.A_to_B.k")

    def substrate(p):
        return np.asarray(plant.solve((0.0, times[-1]), times, params=p, rtol=1e-9).state[:, 0])

    h = 1e-3 * float(params[k])
    slope = (substrate(params.at[k].add(h)) - substrate(params.at[k].add(-h))) / (2 * h)
    return plant, times, substrate(params), slope


@pytest.mark.parametrize("corrector", CORRECTORS)
def test_forward_sensitivity_takes_a_fill_after_a_quiet_phase(refilled, corrector):
    """The substrate and its derivative by the rate constant, before and after the second
    fill. One corrector stepped over that fill, for about 1e-53 after it."""
    plant, times, level, slope = refilled
    _, ys, S = plant.solve_sensitivity(
        None, ["sbr_decay.A_to_B.k"], t_span=(0.0, float(times[-1])), t_eval=times,
        settings=PlantSensitivitySettings(rtol=1e-6, corrector=corrector),
    )
    np.testing.assert_allclose(ys[:, 0], level, rtol=1e-4)
    np.testing.assert_allclose(S[:, 0, 0], slope, rtol=1e-4)


@pytest.mark.parametrize("corrector", CORRECTORS)
def test_forward_sensitivity_crosses_switches_at_rounded_times(make_small_sbr_plant, corrector):
    """Phases in thirds and sevenths of a time unit switch up to 5e-13 from the times the
    unit gives for them, more than a crossing step covers without allowing for it. The
    solve then lands beside the switch: its volumes were 1e-5 off, or its step size
    collapsed. The solids settle within their phase, so that no decant reaches them
    (a kink of its own)."""
    third = 1.0 / 3.0
    s = third / 7
    phases = [
        SBRPhase("fill", s, feed=True),
        SBRPhase("react", third / 3, mixed=True),
        SBRPhase("settle", s, settle=True),
        SBRPhase("decant", s, decant=True),
        SBRPhase("idle", third - 3 * s - third / 3),
    ]
    flow = 40.0 / s
    plant = make_small_sbr_plant(
        "storage", Q=40.0 / third, phases=phases, storage_volume=100.0, feed_flow=flow,
        decant_flow=flow, settling=InterfaceSettling(v_settle=3000.0, area=10.0, remix_rate=300.0),
    )
    cycles = np.arange(1, 4)
    _, ys, S = plant.solve_sensitivity(
        None, ["sbr.decant_flow"], t_span=(0.0, 1.0), t_eval=jnp.asarray(cycles * third),
        settings=PlantSensitivitySettings(rtol=1e-6, corrector=corrector),
    )
    volume = plant.state_names()["sbr"].index("V")
    np.testing.assert_allclose(ys[:, volume], 50.0, rtol=1e-6)
    np.testing.assert_allclose(S[:, volume, 0], -s * cycles, rtol=1e-6)
