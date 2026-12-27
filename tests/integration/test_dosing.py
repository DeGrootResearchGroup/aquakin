"""Chemical dosing: the Reagent value object and the DosingUnit (issue #278).

Covers the reagent composition builder, the dosing-unit spec validation, the
fixed-flow mass balance, and feedback dosing -- the plant auto-wires a PI
controller (the aeration loop's controller, reused) that manipulates the dose
flow to hold a setpoint, with the dose-flow signal computed before the stream
sweep so the dosed output stream can read it.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import DosingUnit, Reagent
from aquakin.plant.control import ExpressionController
from aquakin.plant.cstr import CSTRUnit
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.mixer import RatioSplitter
from aquakin.plant.plant import Plant
from aquakin.plant.streams import Stream
from aquakin.plant.units import FlowContext, SignalFlowUnit


def _tank(asm1, name="tank"):
    return CSTRUnit(name=name, model=asm1, volume=1000.0,
                    input_port_names=["in"], conditions={"T": 293.15})


# --- Reagent ---------------------------------------------------------------

def test_reagent_from_species_is_base_zero(asm1):
    r = Reagent.from_species(asm1, SS=4e5, label="methanol")
    ss = asm1.species_index["SS"]
    assert r.label == "methanol"
    assert float(r.composition[ss]) == 4e5
    # everything not named is zero (a neat reagent, not the model defaults)
    assert float(jnp.sum(r.composition)) == 4e5


# --- spec validation -------------------------------------------------------

def test_requires_exactly_one_mode(asm1):
    r = Reagent.from_species(asm1, SS=4e5)
    with pytest.raises(ValueError, match="exactly one"):
        DosingUnit("d", r)                                   # neither
    with pytest.raises(ValueError, match="exactly one"):
        DosingUnit("d", r, flow=2.0, setpoint=1.0)           # both
    with pytest.raises(ValueError, match="flow must be"):
        DosingUnit("d", r, flow=-1.0)


def test_feedback_needs_sensor_and_species(asm1):
    r = Reagent.from_species(asm1, SS=4e5)
    with pytest.raises(ValueError, match="measured_species= and sensor="):
        DosingUnit("d", r, setpoint=1.0)                     # no sensor/species
    with pytest.raises(ValueError, match="not in the reagent's model"):
        DosingUnit("d", r, setpoint=1.0, measured_species="NOPE", sensor="tank")


def test_fixed_dose_requires_nothing_else(asm1):
    d = DosingUnit("d", Reagent.from_species(asm1, SS=4e5), flow=2.0)
    assert d.state_size == 0
    assert d.required_signals == ()
    assert not d.is_closed_loop


# --- fixed-flow behaviour --------------------------------------------------

def test_fixed_dose_mass_balance(asm1):
    """The dosed stream is the flow-weighted mix of the inlet and the reagent."""
    d = DosingUnit("d", Reagent.from_species(asm1, SS=4e5), flow=2.0)
    C_in = asm1.concentrations({"SS": 60.0}, base="zero")
    s_in = Stream(Q=jnp.asarray(1000.0), C=C_in, model=asm1, scalars={"T": jnp.asarray(291.0)})
    out = d.compute_outputs(jnp.asarray(0.0), jnp.zeros((0,)), {"in": s_in},
                            asm1.default_parameters())["out"]
    ss = asm1.species_index["SS"]
    assert float(out.Q) == pytest.approx(1002.0)
    assert float(out.C[ss]) == pytest.approx((1000 * 60 + 2 * 4e5) / 1002)
    assert float(out.scalars["T"]) == pytest.approx(291.0)   # keeps the line T


def test_fixed_dose_flow_outputs_is_inflow_plus_dose(asm1):
    d = DosingUnit("d", Reagent.from_species(asm1, SS=4e5), flow=2.0)
    out = d.flow_outputs({"in": jnp.asarray(1000.0)}, asm1.default_parameters())
    assert float(out["out"]) == pytest.approx(1002.0)


def test_fixed_dose_in_a_plant_adds_load(asm1):
    p = Plant("fixeddose", time_unit="d")
    p.add_unit(DosingUnit("carbon", Reagent.from_species(asm1, SS=4e5), flow=2.0))
    p.add_unit(_tank(asm1))
    p.add_influent("feed", InfluentSeries.constant(asm1, SS=60.0, SNH=20.0, Q=1000.0),
                   to="carbon.in")
    p.connect("carbon", "tank")
    outs = p.outputs_at(jnp.asarray(0.0), p.initial_state())
    ss = asm1.species_index["SS"]
    assert float(outs[("carbon", "out")].C[ss]) == pytest.approx(
        (1000 * 60 + 2 * 4e5) / 1002)


# --- feedback dosing -------------------------------------------------------

def _feedback_plant(asm1, **dose_kw):
    p = Plant("fbdose", time_unit="d")
    p.add_unit(DosingUnit(
        "carbon", Reagent.from_species(asm1, SS=4e5),
        **{"setpoint": 1.0, "measured_species": "SNO", "sensor": "tank", **dose_kw}))
    p.add_unit(_tank(asm1))
    p.add_influent("feed",
                   InfluentSeries.constant(asm1, SS=60.0, SNH=20.0, SNO=5.0, Q=1000.0),
                   to="carbon.in")
    p.connect("carbon", "tank")
    return p


@pytest.fixture(scope="module")
def feedback_plant(asm1):
    """One saturating feedback-dosing plant, shared by the read-only solve tests
    below so a solve compiled by one is reused by the other (the compiled solve
    is cached on the plant instance)."""
    return _feedback_plant(asm1, flow_max=10.0)


def test_feedback_dose_auto_wires_controller(asm1):
    p = _feedback_plant(asm1, flow_max=10.0)
    p._build_state_layout()
    assert "carbon_dosing" in p.units                        # auto-wired controller
    ctrl = p.units["carbon_dosing"]
    assert ctrl.setpoint == 1.0 and ctrl.measured_species == "SNO"
    assert p.units["carbon"].required_signals == ("_dose_carbon_dosing_flow",)
    # the sensor tap was wired: tank -> controller.measured
    assert any(c.from_unit == "tank" and c.to_unit == "carbon_dosing"
               for c in p.connections)


def test_feedback_dose_measures_a_channel(asm1):
    """A dose may hold a measurement channel: in ASM1 ``NOx`` is ``SNO`` alone,
    so the controller declares that species and doses what the ``SNO`` loop
    doses, at a setpoint far enough above the tank's nitrate to dose."""
    by_channel = _feedback_plant(asm1, setpoint=50.0, flow_max=1e6, measured_species="NOx")
    by_species = _feedback_plant(asm1, setpoint=50.0, flow_max=1e6)
    y = by_species.initial_state()
    np.testing.assert_array_equal(np.asarray(by_channel.initial_state()), np.asarray(y))
    assert by_channel.units["carbon_dosing"].species_read("measured") == {"SNO"}
    channel, species = by_channel.signals_at(0.0, y), by_species.signals_at(0.0, y)
    assert channel.keys() == species.keys()
    for name, value in species.items():
        assert float(channel[name]) == float(value)
    assert any(float(v) != 0.0 for v in species.values())


def test_feedback_dose_solves_and_publishes_signal(feedback_plant):
    p = feedback_plant
    sol = p.solve(t_span=(0.0, 2.0), t_eval=jnp.array([2.0]))
    assert bool(jnp.all(jnp.isfinite(sol.state)))
    sig = p.signals_at(jnp.asarray(2.0), sol.state[-1])
    flow = float(sig["_dose_carbon_dosing_flow"])
    # SNO (5) is far above the setpoint (1), so the controller drives the carbon
    # dose to its upper bound to push denitrification.
    assert flow == pytest.approx(10.0, abs=1e-6)


def test_dose_flow_series_rebuilds_a_feedback_dose_at_each_saved_state(feedback_plant):
    """A feedback dose's flow at each saved state is the controller's signal
    there times the unit's gain: the bus rebuilt by signals_at, not a constant."""
    from aquakin.plant.dosing import dose_flow_series

    p = feedback_plant
    sol = p.solve(t_span=(0.0, 2.0), t_eval=jnp.array([0.0, 1.0, 2.0]))
    params = p.default_parameters()
    unit = p.units["carbon"]
    Q = dose_flow_series(p, "carbon", sol.t_native, sol, params)
    expected = [
        float(p.signals_at(ti, sol.state[i], params)["_dose_carbon_dosing_flow"]) * unit.gain
        for i, ti in enumerate(sol.t_native)
    ]
    assert Q.shape == (3,)
    assert list(Q) == expected
    # Saturated at the controller's upper bound by t = 2 (see the test above),
    # and not before the controller has acted at t = 0.
    assert Q[-1] == pytest.approx(10.0, abs=1e-6) and Q[0] != Q[-1]


def test_feedback_dosing_plant_extended_after_a_solve(asm1):
    """A unit added after a solve re-runs the controller set-up, which keeps the
    dosing controller it already derived (not a second one, which would collide
    by name). The extended plant then solves bit-identically to a plant with the
    same state layout that never solved, and agrees by unit with a plant built
    with the unit from the start to ten times the solver's rtol."""
    def extend(p):
        p.add_unit(_tank(asm1, "tank2"))
        p.connect("tank.out", "tank2.in")

    t_eval = jnp.array([0.5, 1.0])
    edited = _feedback_plant(asm1, flow_max=10.0)
    edited.solve(t_span=(0.0, 1.0), t_eval=t_eval)
    extend(edited)
    sol = edited.solve(t_span=(0.0, 1.0), t_eval=t_eval)
    assert edited.list_units().count("carbon_dosing") == 1

    # Same add order with no solve in between: initial_state() derives the
    # controller before tank2 is added, as the first solve did. Nothing the
    # earlier solve left behind may change the result, so the two are
    # bit-identical.
    same = _feedback_plant(asm1, flow_max=10.0)
    same.initial_state()
    extend(same)
    assert same.list_units() == edited.list_units()
    assert jnp.array_equal(sol.state, same.solve(t_span=(0.0, 1.0), t_eval=t_eval).state)

    # Built with tank2 from the start, the controller is derived after tank2,
    # so the state layout is permuted. That changes the floating-point
    # operation order, and the adaptive implicit solve amplifies round-off
    # (a 1-ulp nudge of one initial value moves this output by up to ~2e-10
    # relative) through its Newton and step-size decisions. The two solve the
    # same ODE, so they agree to the solver's accuracy: rtol 1e-5, a decade
    # above the solve's rtol of 1e-6.
    fresh = _feedback_plant(asm1, flow_max=10.0)
    extend(fresh)
    ref = fresh.solve(t_span=(0.0, 1.0), t_eval=t_eval)
    assert sorted(edited.list_units()) == sorted(fresh.list_units())
    assert edited.list_units() != fresh.list_units()
    for name in fresh.list_units():
        assert jnp.allclose(sol.unit_state(name), ref.unit_state(name), rtol=1e-5, atol=0.0)


def test_grad_flows_through_feedback_dosing(feedback_plant):
    """The gradient through the saturating feedback-dosing solve matches a
    central finite difference (step 1e-3 in a common scale on every
    parameter, the tank's temperature among them). The solves run at
    rtol = atol = 1e-10, so the difference is limited by its O(h**2)
    truncation (~1e-4 relative here) and the check is held at 1e-3. The solve
    uses the same span and save grid as
    test_feedback_dose_solves_and_publishes_signal, and the tolerances are
    runtime arguments, so the difference's forward solves reuse that test's
    compiled solve. About 18 s, over the fast tier's 10 s guideline: the tight
    tolerance doubles the solves, and at 1e-8 the difference is still 2e-3 off
    (the temperature dependence is strong), while it is the fast tier's only
    gradient check through a feedback dose."""
    p = feedback_plant
    base = p.default_parameters()

    def loss(scale):
        sol = p.solve(t_span=(0.0, 2.0), t_eval=jnp.array([2.0]),
                      params=base * scale, rtol=1e-10, atol=1e-10)
        return jnp.sum(sol.state ** 2)

    g = float(jax.grad(loss)(1.0))
    h = 1e-3
    fd = (float(loss(1.0 + h)) - float(loss(1.0 - h))) / (2.0 * h)
    assert g == pytest.approx(fd, rel=1e-3)


def test_shared_dosing_controller_disagreement_raises(asm1):
    p = Plant("bad", time_unit="d")
    r = Reagent.from_species(asm1, SS=4e5)
    p.add_unit(DosingUnit("dA", r, setpoint=1.0, measured_species="SNO",
                          sensor="tank", controller="co"))
    p.add_unit(DosingUnit("dB", r, setpoint=2.0, measured_species="SNO",
                          sensor="tank", controller="co"))     # different setpoint
    p.add_unit(_tank(asm1))
    with pytest.raises(ValueError, match="must agree"):
        p._build_state_layout()


def test_feedback_dose_sensor_must_be_a_reactor(asm1):
    """A feedback sensor that is not a concentration-state reactor (here a
    stateless mixer) is rejected at setup with a clear error, rather than failing
    opaquely deep in the first solve (#353)."""
    from aquakin.plant import MixerUnit
    p = Plant("bad_sensor", time_unit="d")
    r = Reagent.from_species(asm1, SS=4e5)
    p.add_unit(DosingUnit("carbon", r, setpoint=1.0, measured_species="SNO",
                          sensor="mix", flow_max=10.0))
    p.add_unit(MixerUnit("mix", ["a"], asm1))            # stateless: no concentration state
    with pytest.raises(ValueError, match="concentrations from its own state: they follow its feed"):
        p._build_state_layout()


def test_controlled_dose_without_bus_raises(asm1):
    """A feedback dose's compute_outputs called without the signal bus raises,
    rather than silently dosing nothing (the plant always supplies the bus)."""
    p = _feedback_plant(asm1, flow_max=10.0)
    p._build_state_layout()
    d = p.units["carbon"]
    s_in = Stream(Q=jnp.asarray(1000.0), C=asm1.default_concentrations(),
                  model=asm1)
    with pytest.raises(ValueError, match="control-signal bus"):
        d.compute_outputs(jnp.asarray(0.0), jnp.zeros((0,)), {"in": s_in},
                          asm1.default_parameters())          # signals=None


def _ditch(model, recycle, flow="signal", **options):
    """An oxidation ditch as a loop: a 1000 m3 tank fed 1000 m3/d, whose outlet
    is dosed and split, the fraction ``recycle`` going back to the tank. The
    dose, 100 m3/d from t = 1, follows a control law (``flow="signal"``) or is on
    from the start (``flow="fixed"``)."""
    plant = Plant("ditch", time_unit="s", **options)
    plant.add_unit(CSTRUnit("tank", model, volume=1000.0, input_port_names=["feed", "back"],
                            conditions={"T": 293.15}))
    reagent = Reagent.from_species(model, {"B": 100.0})
    plant.add_unit(DosingUnit("dose", reagent, flow=100.0) if flow == "fixed"
                   else DosingUnit("dose", reagent, flow_signal="q"))
    if flow == "signal":
        plant.add_unit(ExpressionController("law", signal_name="q", law="dose*step(t - 1)",
                                            constants={"dose": 100.0}))
    plant.add_unit(RatioSplitter("split", model, {"back": recycle, "out": 1.0 - recycle}))
    plant.add_influent("feed", InfluentSeries.constant(model, {"A": 1.0}, Q=1000.0), to="tank.feed")
    plant.connect("tank", "dose")
    plant.connect("dose", "split")
    plant.connect("split.back", "tank.back")
    return plant


@pytest.mark.parametrize("recycle", [0.9, 0.98, 0.99])
@pytest.mark.parametrize("options", [{}, {"recycle_tol": None}], ids=["default", "fixed_passes"])
def test_a_signal_dose_in_a_recirculating_loop_adds_its_whole_flow(simple_model, recycle, options):
    """What enters leaves: 1000 m3/d before the dose, 1100 after. The flow solve
    took the dose at its nominal 0, and the refinement that made up for it
    stopped at its pass cap in a loop this tight, so 12.5 m3/d of the dose
    disappeared at a recycle of 0.98 and 35.5 at 0.99."""
    plant = _ditch(simple_model, recycle, **options)
    sol = plant.solve((0.0, 5.0), t_eval=jnp.asarray([0.0, 0.5, 2.0, 5.0]))
    out = plant.stream(sol, "split.out")
    np.testing.assert_allclose(out.Q, [1000.0, 1000.0, 1100.0, 1100.0], rtol=1e-6)


def test_the_flow_solve_reads_the_dose_of_its_signal(simple_model):
    """The unit's flow rule gives the dose its outlet carries, gain included, and
    declares the signal it reads; a fixed dose reads none."""
    reagent = Reagent.from_species(simple_model, {"B": 100.0})
    dose = DosingUnit("dose", reagent, flow_signal="q", gain=0.5)
    assert isinstance(dose, SignalFlowUnit) and dose.flow_signal_names() == ("q",)
    assert dose.scheduled_setpoints() == ("q",)
    ctx = FlowContext(t=jnp.asarray(0.0), signals={"q": jnp.asarray(30.0)})
    assert float(dose.flow_outputs({"in": jnp.asarray(10.0)}, None, ctx)["out"]) == 25.0
    fixed = DosingUnit("dose", reagent, flow=5.0)
    assert fixed.flow_signal_names() == () and fixed.scheduled_setpoints() == ()


def test_the_outflow_differentiates_with_respect_to_a_signal_dose_in_a_loop(simple_model):
    """The outflow is the feed plus the dose, so its derivative with respect to
    the dose the law asks for is 1, through the flow solve that reads it."""
    plant = _ditch(simple_model, 0.98)
    y0, params = plant.initial_state(), plant.default_parameters()
    j = plant.parameter_names().index("law.dose")

    def outflow(dose):
        return plant.outputs_at(2.0, y0, params.at[j].set(dose))[("split", "out")].Q

    value, slope = jax.value_and_grad(outflow)(jnp.asarray(100.0))
    assert float(value) == pytest.approx(1100.0, rel=1e-9)
    assert float(slope) == pytest.approx(1.0, rel=1e-9)


@pytest.mark.parametrize("SNO", [0.1, 15.0], ids=["from below", "from above"])
def test_the_feedback_example_doses_carbon_to_its_nitrate_setpoint(asm1, SNO):
    """The example of ``DosingUnit``'s docstring in an anoxic tank fed 20 g N/m3
    of nitrate, more than it removes unaided: ``Kp`` is negative because carbon
    lowers nitrate. The example left it out, and with the positive default the
    dose stays at a limit."""
    p = Plant("post_anoxic", time_unit="d")
    p.add_unit(DosingUnit("carbon", Reagent.from_species(asm1, SS=4e5), setpoint=1.0,
                          measured_species="SNO", sensor="anoxic", Kp=-0.5, Ti=0.5, flow_max=5.0))
    p.add_unit(CSTRUnit("anoxic", asm1, 200.0, ["in"], conditions={"T": 293.15}))
    p.add_influent("feed", InfluentSeries.constant(
        asm1, Q=1000.0, SNO=20.0, SNH=2.0, XB_H=1000.0, XI=500.0, SALK=5.0), to="carbon.in")
    p.connect("carbon.out", "anoxic.in")
    start = p.initial_state().at[asm1.species_index["SNO"]].set(SNO)
    sol = p.solve(t_span=(0.0, 6.0), t_eval=jnp.asarray([0.0, 5.0, 6.0]), y0=start)
    np.testing.assert_allclose(sol.stream("anoxic.out").C_named("SNO")[1:], 1.0, rtol=1e-3)
    dose = np.asarray(sol.stream("carbon.out").Q)[1:] - 1000.0
    assert np.all((dose > 0.1) & (dose < 1.0))
