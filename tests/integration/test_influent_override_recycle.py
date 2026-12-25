"""An influent override reaches the recycle (#1940).

``steady_state(design=...)`` and the operating-scale sensitivities evaluate the
plant at an influent other than its own. The recycle streams must belong to that
influent too: in a loop that passes through no tank they are made of it.

The loop here mixes a strong feed (A = 1, 10 volumes a time) and a weak one
(A = 0.1, 10) and pumps part of the mixture back to the mixer, which changes
nothing the tank behind it receives. With first-order decay ``k = 0.1`` in a
volume of 100 the tank's steady A, for the strong feed's flow times ``q`` and its
strength times ``c``, is ``(10 q c + 1) / (10 q + 20)``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import CSTRUnit, InfluentSeries, Plant, a2o_warm_start, build_a2o
from aquakin.plant.bsm import bsm1_warm_start, bsm2_warm_start, build_bsm1, build_bsm2
from aquakin.plant.mixer import MixerUnit, SetpointSplitter

#: The derivatives of the steady A with respect to q and c, at q = c = 1.
SLOPES = {"influent_flow": 19.0 / 90.0, "influent_concentration": 1.0 / 3.0}
SETTINGS = pytest.mark.parametrize("recycle_tol", [1e-8, None], ids=["refined", "fixed passes"])


def _steady_A(q, c):
    return (10.0 * q * c + 1.0) / (10.0 * q + 20.0)


def _loop(model, recycle_tol, pump=30.0):
    plant = Plant("loop", time_unit="s", recycle_tol=recycle_tol)
    plant.add_unit(CSTRUnit("tank", model, volume=100.0, input_port_names=["inlet"],
                            conditions={"T": 293.15}))
    plant.add_unit(MixerUnit("mix", ["strong", "weak", "back"], model))
    plant.add_unit(SetpointSplitter("split", model, output_port_flows={"back": pump},
                                    remainder_port="out"))
    plant.connect("mix", "split")
    plant.connect("split.back", "mix.back")
    plant.connect("split.out", "tank.inlet")
    for name, A in (("strong", 1.0), ("weak", 0.1)):
        plant.add_influent(name, InfluentSeries.constant(model, {"A": A}, Q=10.0), to=f"mix.{name}")
    return plant


def _operating(kind):
    return [{"kind": kind, "port": "strong", **({"species": "A"} if "conc" in kind else {})}]


@SETTINGS
@pytest.mark.parametrize("q, c", [(2.0, 1.0), (1.0, 2.0), (0.5, 3.0)])
def test_a_steady_state_under_a_design_is_that_of_the_influent_it_gives(simple_model, recycle_tol, q, c):
    """It was 0.628 instead of 0.700 with the strong feed's A doubled."""
    design = {"influent": {"strong": {"Q": jnp.asarray(10.0 * q), "C": jnp.asarray([c, 0.0])}}}
    got = _loop(simple_model, recycle_tol).steady_state(design=design).state[0]
    assert float(got) == pytest.approx(_steady_A(q, c), rel=1e-6)


@SETTINGS
@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_the_steady_state_differentiates_with_respect_to_the_influent(simple_model, recycle_tol, mode):
    plant = _loop(simple_model, recycle_tol)
    for kind, slope in SLOPES.items():
        S = plant.steady_state_sensitivity(
            output_fn=lambda y, *_: y[:1], wrt=[plant.parameter_names()[0]],
            operating=_operating(kind), mode=mode)
        assert float(S[0, -1]) == pytest.approx(slope, rel=1e-5), kind


@SETTINGS
def test_a_solve_differentiates_with_respect_to_the_influent(simple_model, recycle_tol):
    """Two hundred time units of a tank whose slowest rate is 0.3: the steady
    slopes. With the fixed passes the flow's was 11 % off even once the recycle
    saw the override, because the recycle map of the plant's own influent was reused."""
    plant = _loop(simple_model, recycle_tol)
    for kind, slope in SLOPES.items():
        S = plant.dynamic_sensitivity(
            output_fn=lambda sol: sol.state[-1, :1], t_span=(0.0, 200.0),
            t_eval=jnp.asarray([200.0]), wrt=[plant.parameter_names()[0]],
            operating=_operating(kind), mode="forward")
        assert float(np.asarray(S)[0, -1]) == pytest.approx(slope, rel=1e-4), kind


def _bsm2_model():
    from aquakin.plant.bsm.bsm2 import bsm2_asm1_model

    return bsm2_asm1_model()


def _shipped(name, model):
    """A shipped plant's builder, warm start and ammonia state."""
    if name == "a2o":
        return (lambda: build_a2o(model)), a2o_warm_start, "SNH4"
    if name == "bsm1":
        return (lambda: build_bsm1(model)), bsm1_warm_start, "SNH"
    adm1 = aquakin.load_model("adm1")
    return (lambda: build_bsm2(asm1_model=model, adm1_model=adm1)), bsm2_warm_start, "SNH"


@SETTINGS
def test_a_stream_of_the_loop_differentiates_with_respect_to_the_influent(simple_model, recycle_tol):
    """The mixture leaving the loop holds ``A = (10 q c + 1) / (10 q + 10)`` at
    every moment, so its slopes are 0.225 in q and 0.5 in c."""
    plant = _loop(simple_model, recycle_tol)
    for kind, slope in (("influent_flow", 0.225), ("influent_concentration", 0.5)):
        S = plant.dynamic_sensitivity(
            output_fn=lambda sol: sol.stream("split.out").C[-1, :1], t_span=(0.0, 5.0),
            t_eval=jnp.asarray([5.0]), wrt=[plant.parameter_names()[0]],
            operating=_operating(kind), mode="forward")
        assert float(np.asarray(S)[0, -1]) == pytest.approx(slope, rel=1e-6), kind


@pytest.fixture(scope="module",
                params=["bsm1", "a2o", pytest.param("bsm2", marks=pytest.mark.slow)])
def shipped(request, asm1, asm2d):
    """``(rebuilt, overridden, at, scale)`` of a shipped plant: its right-hand
    side at the warm start as functions of the feed's (flow, strength,
    temperature), in a plant built with that feed and in one that has it by
    ``design``; the feed it is at; and the right-hand side's size."""
    model = {"bsm1": lambda: asm1, "a2o": lambda: asm2d, "bsm2": _bsm2_model}[request.param]()
    build, start, ammonia = _shipped(request.param, model)
    C0 = model.concentrations({ammonia: 30.0}, base="defaults")
    at = (18446.0, 1.0, 288.15)

    def plant(Q, c, T):
        p, two = build(), jnp.ones(2)
        p.add_influent("feed", InfluentSeries(
            t=jnp.asarray([0.0, 1e9]), Q=Q * two, C=jnp.tile(c * C0, (2, 1)), model=model, T=T * two),
            **({"to": "inlet_mix.fresh"} if request.param == "bsm1" else {}))
        return p, start(p)

    base, y = plant(*at)
    params = base.default_parameters()

    def rebuilt(Q, c, T):
        return np.asarray(plant(Q, c, T)[0]._rhs(0.0, y, params))

    def overridden(Q, c, T):
        return base._rhs(0.0, y, params, design={"influent": {"feed": {"Q": Q, "C": c * C0, "T": T}}})

    return rebuilt, overridden, at, np.abs(rebuilt(*at)).max()


def test_a_shipped_plant_under_a_design_is_the_plant_with_that_influent(shipped):
    """Flow, strength and temperature. Temperature is no state of these tanks, so
    it goes round the recycle: 57 % (BSM1, BSM2) and 27 % (A2O) of what 5 K does to
    the right-hand side was wrong."""
    rebuilt, overridden, (Q, c, T), size = shipped
    for feed in ((1.4 * Q, c, T), (Q, 1.5 * c, T), (Q, c, T + 5.0)):
        want = rebuilt(*feed)
        got = np.asarray(overridden(*(jnp.asarray(x) for x in feed)))
        np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-10 * size)


def test_a_shipped_plant_differentiates_with_respect_to_a_design(shipped):
    """The derivative to the flow, strength and temperature, forward and reverse,
    against central differences of plants rebuilt on the changed influent."""
    rebuilt, overridden, at, _ = shipped
    point = jnp.asarray(at)
    forward = np.asarray(jax.jacfwd(lambda x: overridden(*x))(point))
    weights = jnp.asarray(np.random.default_rng(0).standard_normal(forward.shape[0]))
    reverse = np.asarray(jax.grad(lambda x: weights @ overridden(*x))(point))
    np.testing.assert_allclose(reverse, np.asarray(weights) @ forward, rtol=1e-8)
    for k, h in enumerate((1.0, 1e-4, 1e-3)):
        up, down = (rebuilt(*(x + s * h * (i == k) for i, x in enumerate(at))) for s in (1.0, -1.0))
        want = (up - down) / (2.0 * h)
        np.testing.assert_allclose(forward[:, k], want, rtol=1e-4, atol=1e-5 * np.abs(want).max())
