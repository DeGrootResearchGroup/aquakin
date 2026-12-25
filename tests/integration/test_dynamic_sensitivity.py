"""Dynamic (transient) plant sensitivity wrappers: ``plant.dynamic_sensitivity``
and ``plant.dynamic_dgsm``.

These differentiate a time-window output through the stiff dynamic solve -- the
dynamic counterpart of the steady-state IFT sensitivity. The wrapper's job is to
pick the adjoint that matches the AD direction (reverse -> the cap-free stable
adjoint; forward -> a forward-capable adjoint), which is the easy thing to get
wrong by hand. The BSM1 solves are stiff plant integrations, so those tests are
slow; the ones on a small tank and splitter are not.
"""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import CSTRUnit, InfluentSeries, Plant, SetpointSplitter

# These are whole-plant stable-adjoint gradient tests: each builds a BSM1 plant and
# differentiates the stiff solve, compiling a multi-GB whole-plant program. Run
# serially in one process, a shard's worth of such tests accumulates compiled XLA
# programs faster than the allocator returns the freed memory to the OS, so the
# process RSS climbs test-by-test until the runner OOM-kills the worker -- the same
# memory wall that excludes the ``heavy`` whole-plant stable-adjoint validation
# tests from CI. So these carry the ``heavy`` marker too and run LOCALLY
# (``pytest -m heavy``), not on the shared CI runner. (Reducing ``max_steps`` does
# not change this: it shrinks only the trajectory buffer, not the compiled program,
# which is fixed by plant size.)
#
# ``max_steps`` is still kept tight -- a 2-day BSM1 solve takes a few hundred steps,
# so the cap below has a wide margin across the perturbed dgsm samples while keeping
# the per-solve saved-trajectory buffer small for fast local runs.
_MAX_STEPS = 8_000
_SETTINGS = aquakin.plant.PlantSensitivitySettings(max_steps=_MAX_STEPS)


def _bsm1():
    from aquakin.plant.bsm import bsm1_warm_start, build_bsm1
    asm1 = aquakin.load_model("asm1")
    infl = asm1.influent({"SS": 60., "SNH": 25., "XS": 200., "XB_H": 50.,
                          "SI": 30., "XI": 25., "SND": 6., "XND": 10.,
                          "SALK": 7.}, Q=18446.0)
    # The ideal clarifier: these tests compare differentiation routes, whose
    # tolerances were set on this plant, and the smaller state keeps them light.
    p = build_bsm1(use_takacs=False)
    p.add_influent("feed", infl)
    return p, asm1, bsm1_warm_start(p)


@pytest.mark.slow
@pytest.mark.heavy
def test_dynamic_sensitivity_modes_match_grad():
    """Reverse and forward dynamic sensitivity agree, match a manual stable-adjoint
    gradient (to machine precision) and finite differences. The wrapper selects the
    adjoint for each direction -- the footgun it exists to remove."""
    p, asm1, y0 = _bsm1()
    base = p.default_parameters()
    t_eval = jnp.linspace(0.0, 2.0, 5)

    def out_fn(sol):                                  # final effluent NO3 and NH4
        return jnp.array([sol.C_named("tank5", "SNO")[-1],
                          sol.C_named("tank5", "SNH")[-1]])

    kw = dict(output_fn=out_fn, t_span=(0.0, 2.0), t_eval=t_eval,
              wrt=["asm1.muA", "asm1.muH"], y0=y0, max_steps=_MAX_STEPS)
    Sr = np.asarray(p.dynamic_sensitivity(base, mode="reverse", **kw))
    Sf = np.asarray(p.dynamic_sensitivity(base, mode="forward", **kw))
    assert Sr.shape == (2, 2)
    assert np.allclose(Sf, Sr, rtol=1e-5, atol=1e-10)   # forward == reverse

    i = p.parameter_index("asm1.muA")
    th = float(base[i])

    def scalar(theta):
        pp = base.at[i].set(theta)
        sol = p.solve((0.0, 2.0), t_eval=t_eval, params=pp, y0=y0,
                      diff=aquakin.DifferentiationConfig(method="stable"),
                      integrator=aquakin.IntegratorConfig(max_steps=_MAX_STEPS))
        return sol.C_named("tank5", "SNO")[-1]

    g = float(jax.grad(scalar)(th))
    h = th * 1e-4
    fd = (scalar(th + h) - scalar(th - h)) / (2.0 * h)
    assert float(Sr[0, 0]) == pytest.approx(g, rel=1e-6)
    assert float(Sr[0, 0]) == pytest.approx(float(fd), rel=1e-4)


@pytest.mark.slow
@pytest.mark.heavy
def test_solve_sensitivity_matches_jacfwd():
    """Plant.solve_sensitivity -- the stable forward [y; S] variational solve
    (default staggered corrector: Kvaerno3 on the lean loop, colored Jacobian,
    cached recycle map) -- is finite and matches forward-mode jacfwd through the
    solve where both are finite. (The controller's error norm bounds S, so the
    same solve stays finite over long horizons where jacfwd through the stiff
    plant goes non-finite.)"""
    p, asm1, y0 = _bsm1()
    base = p.default_parameters()
    wrt = ["asm1.muA", "asm1.muH"]
    T = 2.0
    te = jnp.linspace(0.0, T, 5)
    p._build_state_layout()
    s0, _ = p._state_layout["tank5"]
    snh = s0 + asm1.species_index["SNH"]

    ts, ys, S = p.solve_sensitivity(base, wrt, t_span=(0.0, T), t_eval=te, y0=y0,
                                    settings=_SETTINGS)
    S = np.asarray(S)
    assert np.all(np.isfinite(S))
    assert ts.shape[0] == 5 and ys.shape == (5, y0.shape[0]) and S.shape[2] == 2
    S_aug = S[-1, snh, :]                       # d(tank5 SNH @T)/d[muA, muH]

    idx = [p.parameter_index(w) for w in wrt]

    def out(theta):
        pp = base.at[jnp.asarray(idx)].set(theta)
        sol = p.solve((0.0, T), t_eval=te, params=pp, y0=y0,
                      diff=aquakin.DifferentiationConfig(
                          mode="forward", method="through_solve"),
                      integrator=aquakin.IntegratorConfig(max_steps=_MAX_STEPS))
        return sol.C_named("tank5", "SNH")[-1]

    S_jf = np.asarray(jax.jacfwd(out)(base[jnp.asarray(idx)]))
    assert np.allclose(S_aug, S_jf, rtol=1e-4, atol=1e-10)


def _assert_correctors_agree(plant, params, wrt, *, rtol_S, rtol_y=1e-4, **kw):
    """The staggered and simultaneous correctors give the same trajectory and
    sensitivity, each sensitivity column compared relative to its largest entry."""
    names = {f.name for f in dataclasses.fields(aquakin.plant.PlantSensitivitySettings)}
    fields = {k: kw.pop(k) for k in names & kw.keys()}
    staggered = aquakin.plant.PlantSensitivitySettings(**fields)
    simultaneous = aquakin.plant.PlantSensitivitySettings(corrector="simultaneous", **fields)
    _, ys_st, S_st = plant.solve_sensitivity(params, wrt, settings=staggered, **kw)
    _, ys_si, S_si = plant.solve_sensitivity(params, wrt, settings=simultaneous, **kw)
    S_st, S_si = np.asarray(S_st), np.asarray(S_si)
    assert np.all(np.isfinite(S_st)) and np.all(np.isfinite(S_si))
    scale = np.abs(S_si).max(axis=(0, 1), keepdims=True)
    assert np.max(np.abs(S_st - S_si) / scale) < rtol_S
    assert np.allclose(np.asarray(ys_st), np.asarray(ys_si), rtol=rtol_y, atol=1e-3)


@pytest.mark.slow
@pytest.mark.heavy
def test_solve_sensitivity_correctors_agree_bsm1():
    """On BSM1 over two days the staggered corrector (default) gives the
    simultaneous corrector's sensitivity to the solver tolerance -- the two
    solve the same augmented stages, one by the block-arrow Newton on the whole
    [y; S] system, the other state-first then sensitivity with the same
    factor."""
    p, asm1, y0 = _bsm1()
    _assert_correctors_agree(
        p,
        p.default_parameters(),
        ["asm1.muA", "asm1.muH", "asm1.bH", "asm1.KS"],
        rtol_S=1e-4,
        t_span=(0.0, 2.0),
        t_eval=jnp.linspace(0.0, 2.0, 5),
        y0=y0,
        rtol=1e-6,
        max_steps=_MAX_STEPS,
    )


@pytest.mark.slow
@pytest.mark.heavy
def test_solve_sensitivity_correctors_agree_bsm2_window():
    """The same agreement on a short window of the two-model BSM2 plant under
    the dynamic (dry-weather) influent, across the ASM1 water line and the ADM1
    digester: one water-line and one digester parameter. Both correctors bound
    an RMS error norm, so one component may move several times ``rtol``: the
    largest differences (measured 8e-4 of a sensitivity column's peak, 1.3e-4 of
    a state, at ``rtol=1e-5``) sit in the Takacs settler's blanket layers, whose
    threshold flux switches make them the most step-sequence sensitive. A wrong
    sensitivity stage gives errors of order one."""
    from aquakin.plant.bsm import bsm2_warm_start
    from aquakin.plant.bsm.bsm2 import bsm2_asm1_model, bsm2_parameters, build_bsm2
    from aquakin.plant.influent import load_bsm2_influent

    asm1, adm1 = bsm2_asm1_model(), aquakin.load_model("adm1")
    p = build_bsm2(asm1_model=asm1, adm1_model=adm1)
    p.add_influent("feed", load_bsm2_influent("dry", asm1))
    _assert_correctors_agree(
        p,
        bsm2_parameters(asm1, adm1),
        ["asm1.muA", "adm1.k_m_ac"],
        rtol_S=3e-3,
        rtol_y=5e-4,
        t_span=(0.0, 0.5),
        t_eval=jnp.linspace(0.0, 0.5, 3),
        y0=bsm2_warm_start(p),
        rtol=1e-5,
        atol=1e-3,
        max_steps=_MAX_STEPS,
    )


@pytest.mark.slow
@pytest.mark.heavy
def test_solve_sensitivity_operating_influent_matches_fd():
    """solve_sensitivity differentiates OPERATING parameters -- a multiplicative
    scale on the influent flow and on a species' load -- through the same augmented
    [y;S] solve, matching finite differences. These are operating conditions, not
    kinetic parameters, so they reach the sensitivity only through the influent
    design override; the variational solve gains them over a parameter-only screen.
    """
    from aquakin.plant.bsm import build_bsm1
    from aquakin.plant.influent import InfluentSeries
    p, asm1, y0 = _bsm1()
    base = p.default_parameters()
    T = 0.5
    te = jnp.array([T])
    op = [{"kind": "influent_concentration", "port": "feed", "species": "SNH"},
          {"kind": "influent_flow", "port": "feed"}]
    ts, ys, S = p.solve_sensitivity(base, [], operating=op, t_span=(0.0, T),
                                    t_eval=te, y0=y0, settings=_SETTINGS)
    S = np.asarray(S)
    assert S.shape == (1, y0.shape[0], 2) and np.all(np.isfinite(S))
    p._build_state_layout()
    s0, _ = p._state_layout["tank5"]
    out = s0 + asm1.species_index["SNO"]
    sv = S[-1, out, :]                        # d(tank5 SNO @T)/d[nh_scale, q_scale]
    yb = float(np.asarray(ys)[-1, out])       # unscaled output = the variational primal

    infl = p.influents["feed"]
    eps = 1e-3

    def fd(snh=1.0, q=1.0):                    # re-solve at a scaled influent
        c = np.asarray(infl.C).copy()
        c[:, asm1.species_index["SNH"]] *= snh
        i2 = InfluentSeries(t=infl.t, Q=infl.Q * q, C=jnp.asarray(c),
                            model=asm1, T=infl.T)
        p2 = build_bsm1(use_takacs=False)          # the plant _bsm1() builds
        p2.add_influent("feed", i2)
        return float(p2.solve(
            (0.0, T), t_eval=te, params=base, y0=y0,
            integrator=aquakin.IntegratorConfig(max_steps=_MAX_STEPS),
        ).C_named("tank5", "SNO")[-1])

    assert sv[0] == pytest.approx((fd(snh=1 + eps) - yb) / eps, rel=5e-3)
    assert sv[1] == pytest.approx((fd(q=1 + eps) - yb) / eps, rel=5e-3)


@pytest.mark.slow
@pytest.mark.heavy
def test_dynamic_dgsm_matches_dgsm():
    """plant.dynamic_dgsm screens a transient output globally by reusing
    dynamic_sensitivity per sample. With the same Sobol seed it gives the same
    Sobol total-index bounds as the generic aquakin.dgsm over the same dynamic
    solve -- the wrapper just packages the fn + adjoint and jits the per-sample."""
    p, asm1, y0 = _bsm1()
    base = p.default_parameters()
    screen = ["asm1.muA", "asm1.muH", "asm1.bH"]
    idx = [p.parameter_index(s) for s in screen]
    val = np.array([float(base[i]) for i in idx])
    ranges = np.array([[v * 0.9, v * 1.1] for v in val])
    t_eval = jnp.linspace(0.0, 2.0, 5)

    def out_fn(sol):
        return jnp.array([sol.C_named("tank5", "SNO")[-1]])

    res = p.dynamic_dgsm(ranges, output_fn=out_fn, t_span=(0.0, 2.0), t_eval=t_eval,
                         wrt=screen, n_samples=4, seed=0, y0=y0, mode="reverse",
                         max_steps=_MAX_STEPS)
    assert res.sobol_total_bound.shape == (1, 3)

    def fn(x):
        pp = base.at[jnp.asarray(idx)].set(jnp.asarray(x))
        sol = p.solve((0.0, 2.0), t_eval=t_eval, params=pp, y0=y0,
                      diff=aquakin.DifferentiationConfig(method="stable"),
                      integrator=aquakin.IntegratorConfig(max_steps=_MAX_STEPS))
        return sol.C_named("tank5", "SNO")[-1]

    d = aquakin.dgsm(fn, ranges, input_names=screen, n_samples=4, seed=0,
                     diff=aquakin.DifferentiationConfig(mode="reverse"))
    mine, theirs = dict(res.ranked(0)), dict(d.ranked())
    for s in screen:
        assert mine[s] == pytest.approx(theirs[s], rel=1e-5, abs=1e-12)

    # convergence runs from the retained per-sample data
    counts, bound, se = res.convergence()
    assert bound.shape == (len(counts), 1, 3)


# --- an output that reads a stream, so a parameter directly (#1905) ------------

#: The setpoint and the two operating scales the tests below differentiate by.
_WASTE = "split.waste"
_SCALES = [{"kind": "influent_flow", "port": "feed"},
           {"kind": "influent_concentration", "port": "feed", "species": "A"}]


def _split_plant(model, flow=1.0, strength=1.0):
    """Feed -> tank -> splitter: a pumped waste, a recycle back to the tank and
    the rest as effluent. The feed is scaled by ``flow`` and ``strength``."""
    p = Plant("p", time_unit="s")
    p.add_unit(CSTRUnit("tank", model, volume=100.0, input_port_names=["inlet", "recycle"],
                        conditions={"T": 293.15}))
    p.add_unit(SetpointSplitter("split", model, output_port_flows={"waste": 2.0, "ras": 5.0},
                                remainder_port="eff"))
    p.connect("tank", "split")
    p.connect("split.ras", "tank.recycle")
    p.add_influent("feed", InfluentSeries.constant(model, Q=10.0 * flow, A=1.0 * strength),
                   to="tank.inlet")
    return p


def _effluent_load(sol):
    s = sol.stream("split.eff")
    return s.Q * s.C_named("A")


_WINDOW = dict(t_span=(0.0, 20.0), t_eval=jnp.array([5.0, 20.0]))
_TIGHT = dict(rtol=1e-10, atol=1e-12)


def _load(model, waste=2.0, **scales):
    p = _split_plant(model, **scales)
    sol = p.solve(params=p.parameter_values({_WASTE: waste}), **_WINDOW, **_TIGHT)
    return np.asarray(_effluent_load(sol))


def _central(f, x, h=1e-3):
    return (f(x + h) - f(x - h)) / (2 * h)


def test_a_flow_parameters_direct_effect_on_a_load_is_in_every_mode(simple_model):
    """The effluent load ``Q * C`` depends on the wasted flow through the
    stream's ``Q`` alone: the waste leaves after the tank, so the tank does not
    feel it and the derivative is minus the tank's concentration. Forward mode
    once pushed the states only, and gave exactly 0."""
    p = _split_plant(simple_model)
    kw = dict(output_fn=_effluent_load, wrt=[_WASTE], **_WINDOW, **_TIGHT)
    tank = np.asarray(p.solve(**_WINDOW, **_TIGHT).C_named("tank", "A"))
    for mode in ("forward", "reverse"):
        S = np.asarray(p.dynamic_sensitivity(mode=mode, **kw))
        np.testing.assert_allclose(S, -tank[:, None], rtol=1e-6, err_msg=mode)
    np.testing.assert_allclose(_central(lambda w: _load(simple_model, waste=w), 2.0), -tank,
                               rtol=1e-6)


def test_operating_scales_reach_the_streams_an_output_reads(simple_model):
    """The scales of the influent's flow and strength change the effluent's flow
    as well as the states: the columns match finite differences of plants built
    with the scaled feed, beside a parameter's column and as elasticities."""
    p = _split_plant(simple_model)
    kw = dict(output_fn=_effluent_load, wrt=[_WASTE], operating=_SCALES, mode="forward",
              **_WINDOW, **_TIGHT)
    expected = np.stack([
        _central(lambda w: _load(simple_model, waste=w), 2.0),
        _central(lambda s: _load(simple_model, flow=s), 1.0),
        _central(lambda s: _load(simple_model, strength=s), 1.0),
    ], axis=1)
    np.testing.assert_allclose(np.asarray(p.dynamic_sensitivity(**kw)), expected, rtol=1e-5)
    elastic = np.asarray(p.dynamic_sensitivity(elasticity=True, **kw))
    np.testing.assert_allclose(
        elastic, expected * np.array([2.0, 1.0, 1.0]) / _load(simple_model)[:, None], rtol=1e-5)


def test_the_dgsm_of_a_load_is_the_same_in_both_modes(simple_model):
    """``dynamic_dgsm`` averages the squares of the same derivatives, so a pump
    that sets the load does not screen as uninfluential in forward mode."""
    p = _split_plant(simple_model)
    kw = dict(output_fn=_effluent_load, wrt=[_WASTE], n_samples=2, **_WINDOW, **_TIGHT)
    ranges = jnp.array([[1.0, 3.0]])
    tank = np.asarray(p.solve(**_WINDOW, **_TIGHT).C_named("tank", "A"))
    for mode in ("forward", "reverse"):
        nu = np.asarray(p.dynamic_dgsm(ranges, mode=mode, **kw).nu).ravel()
        np.testing.assert_allclose(nu, tank**2, rtol=1e-6, err_msg=mode)
