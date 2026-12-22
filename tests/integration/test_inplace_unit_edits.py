"""A unit setting edited in place is solved as if the unit had been built so.

A unit's settings are public fields a user may change after construction
(``tank.aeration = Aeration(kla=240)``, ``tank.conditions["T"] = 283.15``,
``sbr.phases[1] = ...``). What a unit derives from them (the aeration vectors,
the rate condition arrays, the PI controller a closed loop needs, an SBR's phase
schedule, a compiled control law, a species mask) used to be built once at
construction, so such an edit was silently ignored (#1470). Each test edits a
unit and compares it with one built with the edited setting from the start.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import (
    Aeration,
    ExpressionController,
    IdealClarifier,
    IdealThickener,
    IFASUnit,
    MBRUnit,
    PIController,
    PrimaryClarifier,
    SBRPhase,
    Sensor,
)
from aquakin.plant.plant import Plant
from aquakin.plant.streams import Stream

_T_EVAL = jnp.linspace(0.0, 40.0, 9)


def _tank_A(plant):
    return np.asarray(plant.solve((0.0, 40.0), t_eval=_T_EVAL).C_named("tank", "A"))


# --- a CSTR's aeration ------------------------------------------------------


@pytest.mark.parametrize("solved_first", [False, True], ids=["before", "after"])
@pytest.mark.parametrize(
    ("built", "edited"),
    [
        (Aeration(kla=0.05, species="A", do_sat=2.0), Aeration(kla=0.4, species="A", do_sat=2.0)),
        (None, Aeration(kla=0.4, species="A", do_sat=2.0)),
        (Aeration(kla=0.05, species="A", do_sat=2.0), None),
    ],
    ids=["kla", "aerate", "unaerate"],
)
def test_an_aeration_edit_solves_as_a_tank_built_with_it(
    make_cstr_plant, built, edited, solved_first
):
    """Replacing ``aeration`` before or after the first solve gives the solution
    of a plant built with the new aeration, and the tank's ``kla`` parameter is
    the new one. The edited kLa moves the tank's steady A off the unedited one
    toward the closed form ``(0.1 + kla*do_sat) / (0.2 + kla)``."""
    plant = make_cstr_plant(aeration=built)
    before = _tank_A(plant) if solved_first else None
    plant.units["tank"].aeration = edited
    fresh = make_cstr_plant(aeration=edited)
    np.testing.assert_array_equal(_tank_A(plant), _tank_A(fresh))
    assert plant.parameter_names() == fresh.parameter_names()
    np.testing.assert_array_equal(plant.parameter_values(), fresh.parameter_values())
    if before is not None:
        assert abs(_tank_A(plant)[-1] - before[-1]) > 1e-2


def test_the_kla_edit_reaches_the_steady_state_closed_form(make_cstr_plant):
    """dA/dt = 0.1 (1 - A) - 0.1 A + kla (do_sat - A): at kla = 0.4 and
    do_sat = 2 the steady state is A = 0.9 / 0.6 = 1.5, which an edit from kla =
    0.05 reaches (a fresh plant is not the reference here)."""
    plant = make_cstr_plant(aeration=Aeration(kla=0.05, species="A", do_sat=2.0))
    plant.solve((0.0, 1.0))
    plant.units["tank"].aeration = Aeration(kla=0.4, species="A", do_sat=2.0)
    A = plant.solve((0.0, 200.0), t_eval=jnp.asarray([200.0])).C_named("tank", "A")[-1]
    assert float(A) == pytest.approx(0.9 / 0.6, rel=1e-6)


def test_a_closed_loop_edit_rederives_its_controller(make_cstr_plant):
    """Changing a closed loop's setpoint after a solve rebuilds the PI controller
    the plant derived for it (it held A at the old setpoint), opening the loop
    withdraws the controller, and closing an open loop adds one: each solves as
    a plant built that way."""
    def loop(setpoint):
        # The bounds stated, as this seconds-clock loop was written for them (#1590).
        return Aeration(do_setpoint=setpoint, species="A", do_sat=2.0, Kp=5.0, Ti=1.0,
                        Tt=0.001, kla_offset=120.0, kla_max=360.0)

    plant = make_cstr_plant(aeration=loop(0.6))
    assert _tank_A(plant)[-1] == pytest.approx(0.6, rel=1e-3)
    plant.units["tank"].aeration = loop(0.8)
    fresh = make_cstr_plant(aeration=loop(0.8))
    np.testing.assert_array_equal(_tank_A(plant), _tank_A(fresh))
    assert _tank_A(plant)[-1] == pytest.approx(0.8, rel=1e-3)
    assert list(plant.units) == list(fresh.units)

    open_loop = Aeration(kla=0.05, species="A", do_sat=2.0)
    plant.units["tank"].aeration = open_loop
    np.testing.assert_array_equal(_tank_A(plant), _tank_A(make_cstr_plant(aeration=open_loop)))
    assert list(plant.units) == ["tank"]

    plant.units["tank"].aeration = loop(0.8)
    np.testing.assert_array_equal(_tank_A(plant), _tank_A(fresh))
    assert list(plant.units) == list(fresh.units)


# --- a kinetic unit's conditions --------------------------------------------


def _T_parameter(plant):
    return float(plant.parameter_values()[plant.parameter_index("tank.T")])


def test_a_conditions_edit_sets_the_static_temperature(make_cstr_plant):
    """An item of ``conditions`` set in place, and ``conditions`` replaced, set
    the tank's temperature parameter ``"tank.T"`` (it stayed 293.15)."""
    plant = make_cstr_plant()
    plant.solve((0.0, 1.0))
    plant.units["tank"].conditions["T"] = 283.15
    assert _T_parameter(plant) == 283.15
    assert float(plant.units["tank"].static_temperature_K()) == 283.15
    plant.units["tank"].conditions = {"T": 303.15}
    assert _T_parameter(plant) == 303.15


def test_conditions_without_a_required_one_are_refused_at_the_solve(make_cstr_plant):
    """Removing the model's ``T`` from ``conditions`` is refused as at
    construction, naming the missing condition."""
    plant = make_cstr_plant()
    plant.units["tank"].conditions = {}
    with pytest.raises(ValueError, match=r"missing required condition values for: \['T'\]"):
        plant.solve((0.0, 1.0))


def test_a_condition_the_model_does_not_declare_is_refused_at_the_solve(make_cstr_plant):
    """A condition added in place that the model does not declare is refused at
    the next solve, as at construction."""
    plant = make_cstr_plant()
    plant.units["tank"].conditions["pH"] = 7.0
    with pytest.raises(ValueError, match=r"Condition field\(s\) \['pH'\] are not declared"):
        plant.solve((0.0, 1.0))


# --- an SBR's phases and settings ---------------------------------------------


def _phases(react=10.0):
    return [
        SBRPhase("fill", 5.0, feed=True),
        SBRPhase("react", react, mixed=True),
        SBRPhase("settle", 5.0, settle=True),
        SBRPhase("decant", 5.0, decant=True),
        SBRPhase("idle", 2.0),
    ]


def _sbr_A(plant):
    t = jnp.linspace(0.0, 54.0, 19)
    return np.asarray(plant.solve((0.0, 54.0), t_eval=t).C_named("sbr", "A"))


def test_an_sbr_phase_edit_solves_as_an_sbr_built_with_it(make_small_sbr_plant):
    """Replacing a phase after a solve (react 10 s -> 5 s, so the cycle is 22 s,
    not 27 s) gives the solution of an SBR built with the new phases."""
    plant = make_small_sbr_plant(feed="continuous")
    before = _sbr_A(plant)
    plant.units["sbr"].phases[1] = SBRPhase("react", 5.0, mixed=True)
    assert plant.units["sbr"].cycle_period == 22.0
    fresh = make_small_sbr_plant(feed="continuous", phases=_phases(react=5.0))
    np.testing.assert_array_equal(_sbr_A(plant), _sbr_A(fresh))
    assert np.max(np.abs(_sbr_A(plant) - before)) > 1e-3


def test_an_sbr_edit_it_refuses_is_refused_at_the_solve(make_small_sbr_plant):
    """An SBR left with no phase is refused at the next solve, with the message
    its constructor gives."""
    plant = make_small_sbr_plant()
    plant.units["sbr"].phases.clear()
    with pytest.raises(ValueError, match="needs at least one phase"):
        plant.solve((0.0, 1.0))


# --- controllers and instruments --------------------------------------------


def _measured(asm1):
    C = jnp.arange(1.0, asm1.n_species + 1)
    return C, {"measured": Stream(Q=jnp.asarray(1.0), C=C, model=asm1)}


def test_an_expression_controller_law_edit_takes_effect(asm1):
    """``law`` edited from ``Kp*[SNH]`` to ``Kp*[SO]`` publishes Kp times SO."""
    C, inputs = _measured(asm1)
    ctl = ExpressionController(
        "c", model=asm1, signal_name="u", law="Kp*[SNH]", constants={"Kp": 2.0}
    )
    ctl.signal_outputs(0.0, jnp.zeros(0), inputs, None)
    ctl.law = "Kp*[SO]"
    out = ctl.signal_outputs(0.0, jnp.zeros(0), inputs, None)["u"]
    assert float(out) == 2.0 * float(C[asm1.species_index["SO"]])


def test_a_sensor_measured_edit_takes_effect(asm1):
    """``measured`` edited from SNH to SO drives the first lag toward SO."""
    C, inputs = _measured(asm1)
    sensor = Sensor("s", model=asm1, measured="SNH", signal_name="m", tau=1.0)
    sensor.measured = "SO"
    assert float(sensor.rhs(0.0, jnp.zeros(1), inputs, None)[0]) == float(
        C[asm1.species_index["SO"]]
    )


def test_a_pi_controller_measured_edit_takes_effect(asm1):
    """``measured_species`` edited from SNH to SO controls SO: at a zero
    integral, with Kp = 1 and no offset, the output is setpoint - SO."""
    C, inputs = _measured(asm1)
    pi = PIController(
        "pi", model=asm1, measured_species="SNH", setpoint=2.0, Kp=1.0, Ti=1.0, Tt=1.0,
        offset=0.0, out_min=-100.0, out_max=100.0, signal_name="u",
    )
    pi.measured_species = "SO"
    out = pi.signal_outputs(0.0, jnp.zeros(1), {pi.input_port: inputs["measured"]}, None)["u"]
    assert float(out) == pytest.approx(2.0 - float(C[asm1.species_index["SO"]]), rel=1e-12)


def test_an_edit_a_sensor_refuses_is_refused_at_its_next_use(asm1):
    """A sensor edited to measure a name that is neither a species nor a
    channel is refused, as at construction."""
    _, inputs = _measured(asm1)
    sensor = Sensor("s", model=asm1, measured="SNH", signal_name="m", tau=1.0)
    sensor.measured = "SNHX"
    with pytest.raises(ValueError, match="measured 'SNHX' is neither a species"):
        sensor.rhs(0.0, jnp.zeros(1), inputs, None)


# --- separators' species masks ----------------------------------------------


@pytest.mark.parametrize(
    ("build", "setting", "species"),
    [
        (lambda m, **kw: IdealClarifier("cl", m, underflow_Q=100.0, **kw),
         "particulate_species", ["XS"]),
        (lambda m, **kw: PrimaryClarifier(name="pc", model=m, volume=900.0, **kw),
         "settling_species", ["XS"]),
        (lambda m, **kw: IdealThickener(name="thk", model=m, target_tss_percent=7.0, **kw),
         "settling_species", ["XS"]),
    ],
    ids=["ideal_clarifier", "primary_clarifier", "thickener"],
)
def test_a_species_list_edit_separates_as_a_unit_built_with_it(asm1, build, setting, species):
    """Settling only XS, set after construction, gives the outlets of a unit
    built so (the edit moved them off the default list's)."""
    C = jnp.linspace(10.0, 200.0, asm1.n_species)
    def outlets(unit):
        inputs = {unit.input_ports[0]: Stream(Q=jnp.asarray(1000.0), C=C, model=asm1)}
        out = unit.compute_outputs(0.0, unit.initial_state(), inputs, None)
        return np.concatenate([np.asarray(out[p].C) for p in sorted(out)])

    unit = build(asm1)
    before = outlets(unit)
    setattr(unit, setting, species)
    np.testing.assert_array_equal(outlets(unit), outlets(build(asm1, **{setting: species})))
    assert np.max(np.abs(outlets(unit) - before)) > 1e-6


def test_an_mbr_particulate_edit_filters_as_an_mbr_built_with_it(asm1):
    """Rejecting only XS, set after construction, gives the permeate of an MBR
    built so: XS at (1 - rejection) of the tank, XB_H passing."""
    def build(**kw):
        return MBRUnit("mbr", asm1, volume=1000.0, waste_flow=20.0, rejection=0.9,
                       conditions={"T": 293.15}, **kw)
    C = jnp.full((asm1.n_species,), 100.0)
    state = jnp.concatenate([C, jnp.zeros(1)])
    feed = {"feed": Stream(Q=jnp.asarray(1000.0), C=C, model=asm1)}
    def permeate(unit):
        return np.asarray(unit.compute_outputs(0.0, state, feed, None)["permeate"].C)

    unit = build(particulate_species=["XB_H"])
    unit.particulate_species = ["XS"]
    np.testing.assert_array_equal(permeate(unit), permeate(build(particulate_species=["XS"])))
    i = asm1.species_index
    assert permeate(unit)[i["XS"]] == pytest.approx(10.0)
    assert permeate(unit)[i["XB_H"]] == pytest.approx(100.0)
    unit.particulate_species = ["NOPE"]
    with pytest.raises(ValueError, match="particulate species 'NOPE'"):
        permeate(unit)


# --- an IFAS tank's film ----------------------------------------------------


def _ifas(asm1, **kw):
    base = dict(
        name="r", model=asm1, volume=1000.0, input_port_names=["in"],
        specific_surface_area=500.0, fill_fraction=0.4, biofilm_thickness=5e-4,
        n_layers=4, conditions={"T": 293.15},
        biofilm_initial=asm1.concentrations(
            {"XB_H": 2.0e4, "XB_A": 2.0e3, "SO": 2.0, "SS": 5.0, "SNH": 5.0}
        ),
    )
    return IFASUnit(**{**base, **kw})


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("specific_surface_area", 250.0),
        ("fill_fraction", 0.2),
        ("diffusivity", 2e-4),
        ("boundary_layer", 1e-5),
        ("n_layers", 6),
    ],
)
def test_an_ifas_edit_reacts_as_a_tank_built_with_it(asm1, setting, value):
    """The film's area, diffusion, boundary layer and grid follow an edit: the
    edited tank's state and rates are those of a tank built with the setting
    (each edit moves the rates off the unedited tank's)."""
    feed = {"in": Stream(Q=jnp.asarray(1000.0), C=asm1.default_concentrations(), model=asm1)}
    params = asm1.default_parameters()
    def rates(unit):
        return np.asarray(unit.rhs(0.0, unit.initial_state(), feed, params))

    unit = _ifas(asm1)
    before = rates(unit)
    setattr(unit, setting, value)
    fresh = _ifas(asm1, **{setting: value})
    assert unit.state_size == fresh.state_size
    np.testing.assert_array_equal(rates(unit), rates(fresh))
    if before.shape == rates(unit).shape:
        assert np.max(np.abs(rates(unit) - before)) > 1e-9


def test_an_ifas_temperature_edit_reaches_the_film_after_a_solve(asm1):
    """``conditions["T"]`` set in place after a solve gives the next solve of a
    tank built at that temperature. The tank's film is first rebuilt inside
    that traced solve, so this also checks that what is rebuilt there is kept
    as concrete arrays, not as tracers that escape the trace."""
    def plant_of(unit):
        p = Plant("p", time_unit="d")
        p.add_unit(unit)
        p.add_influent("feed", asm1.influent({"SS": 100.0, "SNH": 30.0, "SALK": 7.0}, Q=2000.0),
                       to="r.in")
        return p

    def film_SNH(p):
        sol = p.solve((0.0, 1.0), t_eval=jnp.asarray([1.0]))
        return np.asarray(sol.state)[-1]

    plant = plant_of(_ifas(asm1))
    before = film_SNH(plant)
    plant.units["r"].conditions["T"] = 283.15
    np.testing.assert_allclose(
        film_SNH(plant), film_SNH(plant_of(_ifas(asm1, conditions={"T": 283.15}))), rtol=1e-12
    )
    assert np.max(np.abs(film_SNH(plant) - before)) > 1e-6


def test_an_ifas_edit_it_refuses_is_refused_at_its_next_use(asm1):
    """A fill fraction outside (0, 1] set in place is refused when the tank is
    next used, as at construction."""
    unit = _ifas(asm1)
    feed = {"in": Stream(Q=jnp.asarray(1000.0), C=asm1.default_concentrations(), model=asm1)}
    unit.fill_fraction = 1.5
    with pytest.raises(ValueError, match="fill_fraction must be in"):
        unit.rhs(0.0, unit.initial_state(), feed, asm1.default_parameters())


def test_a_digester_gas_species_edit_dilutes_as_a_digester_built_with_it(adm1):
    """The digester's liquid mask (which states the feed dilutes) follows an
    edit of ``gas_species``: with none named, the headspace states are diluted
    too, as in a digester built that way, and differently from before."""
    from aquakin.plant import ADM1DigesterUnit

    C, params = adm1.default_concentrations(), adm1.default_parameters()
    feed = {"inlet": Stream(Q=jnp.asarray(170.0), C=C * 1.5, model=adm1)}

    def rhs(unit):
        return np.asarray(unit.rhs(0.0, C, feed, params))

    edited = ADM1DigesterUnit(name="d", model=adm1, volume=3400.0)
    before = rhs(edited)
    edited.gas_species = ()
    fresh = ADM1DigesterUnit(name="d", model=adm1, volume=3400.0, gas_species=())
    np.testing.assert_array_equal(rhs(edited), rhs(fresh))
    assert np.max(np.abs(rhs(edited) - before)) > 1e-3


# --- the coloured-Jacobian builders follow an edit (#1645) ----------------------

_DECAY_TO = """
model:
  name: to_{product}
  version: "1.0"
  description: "A -> {product}, first order."
  references: []
species:
  - {{name: A, units: mol/L, default_concentration: 1.0}}
  - {{name: B, units: mol/L, default_concentration: 0.0}}
  - {{name: C, units: mol/L, default_concentration: 0.0}}
conditions:
  - {{name: T, units: K, default: 293.15}}
reactions:
  - name: r
    rate: "k * [A]"
    parameters:
      k: {{value: 0.1, units: "s-1"}}
    stoichiometry: {{A: -1, {product}: +1}}
"""


@pytest.fixture(scope="module")
def decay_to(tmp_path_factory):
    """``{product: model}`` for A -> B and A -> C: the same species and rate,
    so a swap changes only the Jacobian's sparsity (which of B, C A feeds)."""
    import aquakin

    folder = tmp_path_factory.mktemp("decay_to")
    models = {}
    for product in ("B", "C"):
        path = folder / f"to_{product}.yaml"
        path.write_text(_DECAY_TO.format(product=product))
        models[product] = aquakin.load_model_from_file(path)
    return models


def _decay_tank(model):
    """A CSTR (V = 100) on ``model``, fed Q = 10 of A = 1."""
    from aquakin.plant import CSTRUnit
    from aquakin.plant.influent import InfluentSeries

    plant = Plant("decay", time_unit="s")
    plant.add_unit(CSTRUnit(name="tank", model=model, volume=100.0, input_port_names=["inlet"],
                            conditions={"T": 293.15}))
    feed = InfluentSeries(t=jnp.asarray([0.0, 100.0]), Q=jnp.full((2,), 10.0),
                          C=jnp.asarray([[1.0, 0.0, 0.0]] * 2), model=model)
    plant.add_influent("feed", feed, to="tank.inlet")
    return plant


def test_a_model_swapped_in_place_gives_the_coloured_gradient_of_the_new_model(decay_to):
    """A tank's ``model`` swapped from A -> B to A -> C after a coloured
    gradient: the next coloured gradient of C(20) by k is the new model's,
    against a central finite difference of the edited plant. The builders of
    the A -> B sparsity used to be kept, giving 12.45 for 2.64 (#1645)."""
    import jax

    import aquakin

    colored = aquakin.IntegratorConfig(colored_jacobian=True)
    plant = _decay_tank(decay_to["B"])

    def C_at_20(params):
        sol = plant.solve((0.0, 20.0), t_eval=jnp.asarray([20.0]), params=params,
                          integrator=colored)
        return sol.C_named("tank", "C")[0]

    params = plant.default_parameters()
    jax.grad(C_at_20)(params)  # builds the A -> B builders
    plant.units["tank"].model = decay_to["C"]
    params = plant.default_parameters()
    i = plant.parameter_index("to_C.r.k")
    gradient = float(jax.grad(C_at_20)(params)[i])
    h = 1e-5
    central = (float(C_at_20(params.at[i].add(h))) - float(C_at_20(params.at[i].add(-h)))) / (2 * h)
    # rtol 1e-6 adaptive solves differenced at h = 1e-5 of k = 0.1: about 1e-5.
    assert gradient == pytest.approx(central, rel=1e-4)
    assert gradient == pytest.approx(2.6374, rel=1e-4)


def test_a_coloured_solve_after_an_ifas_grid_edit_is_the_new_grid_s(asm1):
    """``n_layers`` set in place after a coloured solve: the next coloured
    solve is that of a tank built with the new grid. The builders sized for
    the old state used to be kept, and the solve failed on their shapes."""
    import aquakin

    colored = aquakin.IntegratorConfig(colored_jacobian=True)

    def plant_of(unit):
        p = Plant("p", time_unit="d")
        p.add_unit(unit)
        p.add_influent("feed", asm1.influent({"SS": 100.0, "SNH": 30.0, "SALK": 7.0}, Q=2000.0),
                       to="r.in")
        return p

    def final(p):
        return np.asarray(p.solve((0.0, 0.5), t_eval=jnp.asarray([0.5]),
                                  integrator=colored).state)[-1]

    plant = plant_of(_ifas(asm1))
    final(plant)
    plant.units["r"].n_layers = 6
    np.testing.assert_allclose(final(plant), final(plant_of(_ifas(asm1, n_layers=6))), rtol=1e-10)


# --- the recycle maps' constancy verdicts follow an edit (#1712) -----------------


def _clarifier_loop(asm1, pump):
    """A recycle loop of stateless units whose concentrations depend on its
    flows: a mixer, an ideal clarifier (underflow 200 m³/d) and a pump
    returning ``pump`` of the underflow, the rest wasted into a tank. On the
    fixed-pass recycle path (``recycle_tol=None``), so a stale cached map is
    not iterated away."""
    from aquakin.plant import CSTRUnit, MixerUnit, SetpointSplitter
    from aquakin.plant.influent import InfluentSeries

    plant = Plant("loop", time_unit="d", recycle_tol=None)
    plant.add_unit(MixerUnit(name="mix", input_port_names=["feed", "rec"], model=asm1))
    plant.add_unit(IdealClarifier(name="clar", model=asm1, underflow_Q=200.0))
    plant.add_unit(SetpointSplitter(name="pump", model=asm1, output_port_flows={"rec": pump},
                                    remainder_port="waste"))
    plant.add_unit(CSTRUnit(name="tank", model=asm1, volume=50.0, input_port_names=["in"],
                            conditions={"T": 293.15}))
    plant.connect("mix.out", "clar.inlet")
    plant.connect("clar.underflow", "pump.in")
    plant.connect("pump.rec", "mix.rec")
    plant.connect("pump.waste", "tank.in")
    plant.add_influent("in", InfluentSeries.constant(asm1, Q=1000.0, XS=100.0, SS=50.0),
                       to="mix.feed")
    return plant


def test_a_pump_made_a_schedule_in_place_stops_the_cached_recycle_map(asm1):
    """A constant recycle pump edited in place to a schedule of time: the
    plant no longer caches the loop's recycle map (which the schedule moves),
    and its tank follows the plant built with the schedule. The verdicts of
    the constant pump were kept, and the map cached at the solve's start left
    the tank 19 % low after the switch."""
    schedule = "50 + 100*step(t - 0.5)"
    t_eval = jnp.linspace(0.0, 1.0, 5)
    plant = _clarifier_loop(asm1, 50.0)
    plant.solve((0.0, 1.0), t_eval=t_eval)
    plant.units["pump"].output_port_flows = {"rec": schedule}
    edited = plant.solve((0.0, 1.0), t_eval=t_eval)
    fresh = _clarifier_loop(asm1, schedule)
    built = fresh.solve((0.0, 1.0), t_eval=t_eval)
    assert plant._recycle.cache_flags() == fresh._recycle.cache_flags()
    # The same solve of the same plant: rtol 1e-6 solves, held two decades above.
    np.testing.assert_allclose(np.asarray(edited.C_named("tank", "XS")),
                               np.asarray(built.C_named("tank", "XS")), rtol=1e-4)
    assert float(built.C_named("tank", "XS")[-1]) > 1100.0  # the switch raised it
