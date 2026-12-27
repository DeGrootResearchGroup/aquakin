"""Membrane bioreactor: high-MLSS reactor + membrane separation.

The membrane retains the solids (high MLSS, near solids-free permeate), solids
leave only by wasting (SRT = V/Q_waste, decoupled from HRT), and a fouling state
drives the trans-membrane pressure. Aeration reuses the CSTR machinery, including
auto-wired DO control.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import Aeration, CSTRUnit, MBRUnit, SetpointSplitter
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.plant import Plant
from aquakin.plant.streams import Stream
from tests.helpers import constant_feed

_PARTS = ["XI", "XS", "XB_H", "XB_A", "XP", "XND"]


def _mbr(asm1, **kw):
    kw.setdefault("aeration", Aeration(kla=240.0))
    kw.setdefault("waste_flow", 20.0)
    kw.setdefault("particulate_species", _PARTS)
    kw.setdefault("conditions", {"T": 293.15})
    kw.setdefault("volume", 1000.0)
    kw.setdefault("rejection", 0.999)
    kw.setdefault("membrane_area", 500.0)
    return MBRUnit("mbr", asm1, **kw)


def _plant(asm1, mbr, Q=1000.0, **extra):
    p = Plant("mbr_plant", time_unit="d")
    p.add_unit(mbr)
    p.add_influent("feed", InfluentSeries.constant(
        asm1, SS=300.0, SNH=40.0, XS=200.0, XB_H=80.0, Q=Q, **extra), to="mbr.feed")
    return p


# --- construction / validation ---------------------------------------------

def test_state_and_ports(asm1):
    mbr = _mbr(asm1)
    assert mbr.state_size == asm1.n_species + 1          # C + fouling resistance
    assert mbr.output_ports == ["permeate", "waste"]
    assert mbr.input_ports == ["feed"]


def test_validation(asm1):
    with pytest.raises(ValueError, match="rejection must be in"):
        _mbr(asm1, rejection=1.5)
    with pytest.raises(ValueError, match="waste_flow must be"):
        _mbr(asm1, waste_flow=-1.0)
    with pytest.raises(ValueError, match="missing required condition values"):
        MBRUnit("m", asm1, volume=1.0, particulate_species=_PARTS)
    with pytest.raises(ValueError, match="particulate species"):
        _mbr(asm1, particulate_species=["NOPE"])


# --- membrane separation ----------------------------------------------------

def test_permeate_rejects_particulates_passes_solubles(asm1):
    mbr = _mbr(asm1, rejection=0.99)
    C = asm1.concentrations({"XB_H": 2000.0, "SS": 5.0})
    s_in = Stream(Q=jnp.asarray(1000.0), C=asm1.default_concentrations(),
                  model=asm1)
    state = jnp.concatenate([C, jnp.zeros((1,))])
    outs = mbr.compute_outputs(jnp.asarray(0.0), state, {"feed": s_in},
                               asm1.default_parameters())
    perm, waste = outs["permeate"], outs["waste"]
    xbh, ss = asm1.species_index["XB_H"], asm1.species_index["SS"]
    assert float(perm.C[xbh]) == pytest.approx(0.01 * 2000.0)   # (1-rej)*reactor
    assert float(perm.C[ss]) == pytest.approx(5.0)              # soluble passes
    assert float(waste.C[xbh]) == pytest.approx(2000.0)         # waste at full MLSS
    # constant volume: permeate + waste = feed
    assert float(perm.Q + waste.Q) == pytest.approx(1000.0)



@pytest.mark.parametrize("named", [None, []])
@pytest.mark.parametrize("model_name", ["asm1", "asm3"])
def test_unnamed_particulates_are_the_models_particulates(request, model_name, named):
    """Left unnamed (or an empty list, as a saved spec writes it), the membrane
    rejects every species the model marks particulate and passes the rest.

    The empty default once rejected nothing, so the unit was a CSTR with a side
    draw: no solids retention, and the nitrifiers washed out with the permeate.
    """
    model = request.getfixturevalue(model_name)
    kw = {} if named is None else {"particulate_species": named}
    mbr = MBRUnit("mbr", model, volume=1000.0, waste_flow=20.0, rejection=0.99,
                  conditions={"T": 293.15}, **kw)
    C = jnp.full((model.n_species,), 100.0)
    feed = Stream(Q=jnp.asarray(1000.0), C=model.default_concentrations(), model=model)
    state = jnp.concatenate([C, jnp.zeros((1,))])
    perm = mbr.compute_outputs(jnp.asarray(0.0), state, {"feed": feed},
                               model.default_parameters())["permeate"]
    expected = [1.0 if model.species_phases[s] == "particulate" else 100.0
                for s in model.species]
    assert sum(e == 1.0 for e in expected) >= 5
    np.testing.assert_allclose(np.asarray(perm.C), expected, rtol=1e-12)

def test_flow_split_constant_volume(asm1):
    mbr = _mbr(asm1, waste_flow=30.0)
    out = mbr.flow_outputs({"feed": jnp.asarray(1000.0)}, asm1.default_parameters())
    assert float(out["permeate"]) == pytest.approx(970.0)
    assert float(out["waste"]) == pytest.approx(30.0)


# --- the reactor: high MLSS, SRT control ------------------------------------

def test_membrane_retains_solids_high_mlss(asm1):
    """At a 1-day HRT the membrane retains the biomass (high MLSS) where a
    clarifier-less CSTR would wash it out; the permeate is near solids-free."""
    mbr = _mbr(asm1)
    p = _plant(asm1, mbr)
    sol = p.solve(t_span=(0.0, 40.0), t_eval=jnp.linspace(0.0, 40.0, 81))
    assert np.all(np.isfinite(np.asarray(sol.state)))
    xbh = asm1.species_index["XB_H"]
    react = float(sol.state[-1, xbh])
    perm = p.stream(sol, "mbr.permeate")
    assert react > 500.0                                       # solids retained
    assert float(perm.C[-1, xbh]) == pytest.approx(0.001 * react, rel=1e-3)


def test_srt_set_by_wasting(asm1):
    """The inert solids follow the SRT the wasting sets, by hand.

    ``XI`` takes part in no ASM1 reaction, so in the MBR it obeys
    ``V dXI/dt = Q XI_in - (Q_w + (1 - rej) Q_perm) XI``: a first-order approach
    to ``Q XI_in / (Q_w + (1 - rej) Q_perm)`` with rate ``(Q_w + (1 - rej) Q_perm)
    / V``, i.e. 1/SRT with the membrane's small solids leak. The solve
    (``rtol=1e-6``) matches the closed form to 3.1e-7 (measured), so
    ``rel=1e-5``. More wasting also lowers the steady biomass."""
    Q, V, rej, xi_in, t_end = 1000.0, 1000.0, 0.999, 50.0, 40.0
    xi, xbh = asm1.species_index["XI"], asm1.species_index["XB_H"]

    def solve(qw):
        mbr = _mbr(asm1, waste_flow=qw, volume=V, rejection=rej)
        sol = _plant(asm1, mbr, Q=Q, XI=xi_in).solve(
            t_span=(0.0, t_end), t_eval=jnp.array([0.0, t_end]))
        loss = qw + (1.0 - rej) * (Q - qw)                    # solids-leaving flow
        xi_ss = Q * xi_in / loss
        x0 = float(sol.state[0, xi])
        expected = xi_ss + (x0 - xi_ss) * np.exp(-loss / V * t_end)
        assert float(sol.state[-1, xi]) == pytest.approx(expected, rel=1e-5), qw
        return float(sol.state[-1, xbh])

    assert solve(10.0) > solve(40.0)                          # less waste -> more MLSS


# --- fouling / TMP ----------------------------------------------------------

@pytest.fixture(scope="module")
def fouling_plant(asm1):
    """One fouling MBR plant, shared by the read-only tests below so a solve
    compiled by one is reused by the other (the compiled solve is cached on the
    plant instance)."""
    mbr = _mbr(asm1, fouling_rate=1e-3, fouling_relax=0.1)
    return mbr, _plant(asm1, mbr)


def test_fouling_grows_and_drives_tmp(asm1, fouling_plant):
    """The fouling resistance follows its closed form and drives the TMP.

    ``dR_f/dt = rate J - relax R_f`` with a constant flux ``J = Q_perm / area``
    gives ``R_f(t) = (rate J / relax) (1 - exp(-relax t))`` from ``R_f(0) = 0``.
    The solve (``rtol=1e-6``) matches it to 4e-7 relative (measured), so
    ``rtol=1e-5``. The TMP is ``mu J (R_m + R_f)``."""
    mbr, p = fouling_plant
    t = jnp.linspace(0.0, 20.0, 41)
    sol = p.solve(t_span=(0.0, 20.0), t_eval=t)
    R_f = np.asarray(sol.state[:, asm1.n_species])
    q_perm = 1000.0 - mbr.waste_flow
    J = q_perm / mbr.membrane_area
    R_ss = mbr.fouling_rate * J / mbr.fouling_relax
    np.testing.assert_allclose(
        R_f, R_ss * (1.0 - np.exp(-mbr.fouling_relax * np.asarray(t))), rtol=1e-5, atol=1e-12)
    perm = p.stream(sol, "mbr.permeate")
    tmp_end = float(mbr.tmp(jnp.asarray(R_f[-1]), perm.Q[-1]))
    assert tmp_end == pytest.approx(
        mbr.tmp_viscosity * J * (mbr.membrane_resistance + R_f[-1]), rel=1e-9)
    assert tmp_end > float(mbr.tmp(jnp.asarray(R_f[1]), perm.Q[1]))  # TMP rises with fouling


def test_no_fouling_by_default(asm1):
    mbr = _mbr(asm1)                                          # fouling_rate=0
    p = _plant(asm1, mbr)
    sol = p.solve(t_span=(0.0, 10.0), t_eval=jnp.array([10.0]))
    assert float(sol.state[-1, asm1.n_species]) == 0.0              # dR_f/dt = 0 exactly


def test_fouling_coefficients_are_named_plant_parameters(fouling_plant):
    """The fouling rate and relaxation are plant parameters right after the
    tank's aeration parameters (then the unit's other operating parameters),
    seeded by the values the unit was built with."""
    _, p = fouling_plant
    names = p.parameter_names()
    assert names[-10:] == [
        "mbr.kla",
        "mbr.alpha",
        "mbr.beta",
        "mbr.do_sat",
        "mbr.fouling_rate",
        "mbr.fouling_relax",
        "mbr.waste_flow",
        "mbr.rejection",
        "mbr.membrane_area",
        "mbr.T",
    ]
    base = p.default_parameters()
    assert float(base[p.parameter_index("mbr.fouling_rate")]) == 1e-3
    assert float(base[p.parameter_index("mbr.fouling_relax")]) == 0.1


def _fouling(a, b, J, t):
    """The closed-form fouling resistance from R_f(0) = 0 and its derivatives
    in the fouling rate ``a`` and relaxation ``b``."""
    e = np.exp(-b * t)
    R = a * J / b * (1.0 - e)
    dR_da = J / b * (1.0 - e)
    dR_db = -a * J / b**2 * (1.0 - e) + a * J / b * t * e
    return R, dR_da, dR_db


def test_fouling_follows_the_parameter_values_and_their_gradient(asm1, fouling_plant):
    """A parameter vector with other fouling coefficients changes the solve,
    and jax.grad of R_f(t) in each coefficient is the closed form. The solve
    runs at rtol=1e-10, so the values and gradients hold to 1e-7."""
    mbr, p = fouling_plant
    base = p.default_parameters()
    ia, ib = p.parameter_index("mbr.fouling_rate"), p.parameter_index("mbr.fouling_relax")
    J = (1000.0 - mbr.waste_flow) / mbr.membrane_area
    t_end, a, b = 5.0, 2e-3, 0.3

    def r_f(theta):
        params = base.at[ia].set(theta[0]).at[ib].set(theta[1])
        sol = p.solve(t_span=(0.0, t_end), t_eval=jnp.array([t_end]), params=params,
                      rtol=1e-10, atol=1e-12)
        return sol.state[-1, asm1.n_species]

    R, dR_da, dR_db = _fouling(a, b, J, t_end)
    theta = jnp.array([a, b])
    assert float(r_f(theta)) == pytest.approx(R, rel=1e-7)
    np.testing.assert_allclose(np.asarray(jax.grad(r_f)(theta)), [dR_da, dR_db], rtol=1e-7)


def test_steady_fouling_elasticities(asm1, fouling_plant):
    """At steady state R_f = a J / b, so its elasticity is +1 in the fouling
    rate and -1 in the relaxation, through the plant's IFT sensitivity."""
    _, p = fouling_plant
    params = p.default_parameters()
    ss = p.steady_state(params, tol=1e-12)
    names = ["mbr.fouling_rate", "mbr.fouling_relax"]
    s = p.steady_state_sensitivity(
        params, output_fn=lambda y: y[asm1.n_species], wrt=names, state=ss.state,
        elasticity=True,
    )
    np.testing.assert_allclose(np.asarray(s).ravel(), [1.0, -1.0], rtol=1e-8)


# --- aeration reuse (DO control auto-wiring) --------------------------------

def test_open_loop_aeration(asm1):
    mbr = _mbr(asm1, aeration=Aeration(kla=180.0))
    assert mbr.required_signals == ()
    assert float(mbr.oxygen_kla()) == 180.0


def test_do_control_auto_wires_a_controller(asm1):
    mbr = _mbr(asm1, aeration=Aeration(do_setpoint=2.0))
    p = _plant(asm1, mbr)
    p._build_state_layout()                                   # materialises + validates
    assert mbr.required_signals == ("_aer_mbr_kla",)
    assert "mbr_aeration" in p.units                          # auto-wired PI controller
    sol = p.solve(t_span=(0.0, 5.0), t_eval=jnp.array([5.0]))
    assert np.all(np.isfinite(np.asarray(sol.state)))


# --- seasonal temperature ---------------------------------------------------

def test_inlet_temperature_propagates_and_drives_kinetics(asm1):
    """The MBR carries the flow-weighted inlet temperature onto its outlet streams
    and feeds it to the (Arrhenius) kinetics, like a CSTR -- not the static
    condition. A warmer feed nitrifies faster, so the ammonia derivative differs."""
    mbr = _mbr(asm1)
    C = asm1.concentrations({"XB_H": 2000.0, "XB_A": 120.0, "SNH": 30.0, "SO": 2.0})
    state = jnp.concatenate([C, jnp.zeros((1,))])
    p = asm1.default_parameters()
    cold = Stream(Q=jnp.asarray(1000.0), C=asm1.default_concentrations(),
                  model=asm1, scalars={"T": jnp.asarray(283.15)})
    warm = Stream(Q=jnp.asarray(1000.0), C=asm1.default_concentrations(),
                  model=asm1, scalars={"T": jnp.asarray(303.15)})
    outs = mbr.compute_outputs(jnp.asarray(0.0), state, {"feed": cold}, p)
    assert float(outs["permeate"].scalars["T"]) == pytest.approx(283.15)  # carried downstream
    assert float(outs["waste"].scalars["T"]) == pytest.approx(283.15)
    snh = asm1.species_index["SNH"]
    dC_cold = mbr.rhs(jnp.asarray(0.0), state, {"feed": cold}, p)
    dC_warm = mbr.rhs(jnp.asarray(0.0), state, {"feed": warm}, p)
    assert float(dC_cold[snh]) != float(dC_warm[snh])           # T drives kinetics


# --- mass balance -----------------------------------------------------------

def test_mass_balance_closes(asm1):
    """Regression for #348: a plant containing an MBR must close its mass balance.
    The inventory reads the fixed reactor volume (not the fouling resistance), and
    the aeration-O2 / reaction-gas term treats the MBR as a reactive aerated unit."""
    mbr = _mbr(asm1)
    p = _plant(asm1, mbr)
    sol = p.solve(t_span=(0.0, 60.0), t_eval=jnp.linspace(40.0, 60.0, 21))  # near steady
    mb = p.mass_balance(sol)
    # The balance integrates the saved flows by the trapezoid rule on a 1-day
    # grid; it closes to 1.9e-6 of the inflow here (measured: 5e-8 on a 0.25-day
    # grid), so 1e-4 holds the quadrature error with margin.
    for q in ("COD", "N"):
        assert abs(mb[q].imbalance) < 1e-4 * abs(mb[q].inflow)


# --- AD ---------------------------------------------------------------------

def test_grad_through_mbr(fouling_plant):
    """The gradient through the fouling plant's solve matches a central finite
    difference (step 1e-4 in a common scale on every parameter). The solve uses
    the same span and save grid as test_fouling_grows_and_drives_tmp, so the
    difference's forward solves reuse that test's compiled solve."""
    _, p = fouling_plant
    base = p.default_parameters()

    def loss(s):
        sol = p.solve(t_span=(0.0, 20.0), t_eval=jnp.linspace(0.0, 20.0, 41), params=base * s)
        return jnp.sum(sol.state[-1] ** 2)

    g = float(jax.grad(loss)(1.0))
    h = 1e-4
    fd = (float(loss(1.0 + h)) - float(loss(1.0 - h))) / (2.0 * h)
    assert g == pytest.approx(fd, rel=1e-5)


def test_a_feed_below_the_waste_flow_is_all_wasted(asm1):
    """The waste pump drew waste_flow whatever arrived, so a 200 m3/d feed left
    as 500 m3/d of waste from a constant-volume tank. The outflows now sum to
    the feed: all of it wasted, no permeate; above waste_flow the split is the
    feed less the waste, as before. The rule the recycle solve reads is the pumped
    one throughout, linear in the feed (#2047)."""
    mbr = _mbr(asm1, waste_flow=500.0)
    C = asm1.default_concentrations()
    for Q, waste in ((200.0, 200.0), (5000.0, 500.0)):
        feed = {"feed": Stream(Q=jnp.asarray(Q), C=C, model=asm1)}
        out = mbr.compute_outputs(jnp.asarray(0.0), mbr.initial_state(), feed, None)
        flows = mbr.flow_outputs({"feed": jnp.asarray(Q)}, None)
        assert float(out["waste"].Q) == waste
        assert float(out["permeate"].Q) == Q - waste
        assert float(flows["waste"]) == 500.0
        assert float(flows["permeate"]) == Q - 500.0


@pytest.mark.parametrize("recycle_tol", [1e-8, None])
def test_an_mbr_whose_drawn_sludge_is_recirculated_solves(simple_model, recycle_tol):
    """Feed 100 to an anoxic tank and on to an MBR that draws 405, of which a
    splitter wastes 5 and returns 400: four times the feed. It was refused as a
    loop with no outlet, because at zero recycle the draw exceeds what arrives.
    By hand: 500 through the tanks, 95 of permeate, and A from the two tanks'
    balances with its first-order decay."""
    feed, draw, waste, k = 100.0, 405.0, 5.0, float(simple_model.default_parameters()[0])
    v_anoxic, v_mbr = 50.0 / k, 100.0 / k
    plant = Plant("p", time_unit="s", recycle_tol=recycle_tol)
    plant.add_unit(CSTRUnit("anoxic", simple_model, v_anoxic, ["feed", "return"], conditions={"T": 293.15}))
    plant.add_unit(MBRUnit("mbr", simple_model, v_mbr, waste_flow=draw, conditions={"T": 293.15}))
    plant.add_unit(SetpointSplitter("sludge", simple_model, {"waste": waste}, remainder_port="return"))
    plant.add_influent("feed", constant_feed(simple_model, Q=feed, C=(1.0, 0.0)), to="anoxic.feed")
    plant.connect("anoxic", "mbr")
    plant.connect("mbr.waste", "sludge")
    plant.connect("sludge.return", "anoxic.return")

    steady = plant.steady_state()
    assert bool(steady.converged)
    out = plant.outputs_at(0.0, steady.state)
    flows = {port: float(out[port].Q) for port in
             (("anoxic", "out"), ("mbr", "permeate"), ("sludge", "waste"), ("sludge", "return"))}
    assert flows == pytest.approx({("anoxic", "out"): 500.0, ("mbr", "permeate"): 95.0,
                                   ("sludge", "waste"): 5.0, ("sludge", "return"): 400.0}, rel=1e-9)
    balances = np.array([[-500.0 - k * v_anoxic, 400.0], [500.0, -500.0 - k * v_mbr]])
    A = np.linalg.solve(balances, [-feed * 1.0, 0.0])
    got = [float(out[port].C[0]) for port in (("anoxic", "out"), ("mbr", "permeate"))]
    np.testing.assert_allclose(got, A, rtol=1e-6)


def test_a_feed_below_the_waste_flow_is_all_wasted_in_a_plant_with_a_recycle(simple_model):
    """A feed of 100 to a tank that recirculates 300 to itself and on to an MBR
    whose waste pump asks for 150: it draws the 100 that arrive, the permeate
    stops, and what goes in comes out. A then follows from the two tanks' balances."""
    k = float(simple_model.default_parameters()[0])
    plant = Plant("p", time_unit="s")
    plant.add_unit(CSTRUnit("anoxic", simple_model, 50.0 / k, ["feed", "return"], conditions={"T": 293.15}))
    plant.add_unit(SetpointSplitter("split", simple_model, {"return": 300.0}, remainder_port="on"))
    plant.add_unit(MBRUnit("mbr", simple_model, 100.0 / k, waste_flow=150.0, conditions={"T": 293.15}))
    plant.add_influent("feed", constant_feed(simple_model, Q=100.0, C=(1.0, 0.0)), to="anoxic.feed")
    plant.connect("anoxic", "split")
    plant.connect("split.return", "anoxic.return")
    plant.connect("split.on", "mbr")
    steady = plant.steady_state()
    assert bool(steady.converged)
    out = plant.outputs_at(0.0, steady.state)
    assert float(out["mbr", "waste"].Q) == pytest.approx(100.0, rel=1e-9)
    assert float(out["mbr", "permeate"].Q) == pytest.approx(0.0, abs=1e-9)
    # A leaves tank one at 100 / (100 + 50) and the MBR at that times 100 / (100 + 100).
    np.testing.assert_allclose(out["mbr", "waste"].C, [1.0 / 3.0, 2.0 / 3.0], rtol=1e-6)
