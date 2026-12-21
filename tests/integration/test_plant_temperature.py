"""Plant.set_temperature and the influent/plant model-mismatch error."""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import InterfaceSettling, SBRPhase, SBRUnit
from aquakin.plant.bsm import (
    bsm2_asm1_model,
    bsm2_constant_influent,
    build_bsm1,
    build_bsm2,
)
from aquakin.plant.cstr import CSTRUnit
from aquakin.plant.influent import InfluentExpression, InfluentSeries
from aquakin.plant.mixer import MixerUnit, RatioSplitter
from aquakin.plant.plant import Plant

# ----- set_temperature (construction only; fast) --------------------------

def test_set_temperature_sets_all_reactors_in_kelvin(asm1):
    plant = build_bsm1(asm1)
    ret = plant.set_temperature(10.0)
    assert ret is plant  # chainable
    for i in range(1, 6):
        assert plant.units[f"tank{i}"].conditions["T"] == pytest.approx(283.15)
        # the precomputed rate-evaluation array tracks it too
        assert float(plant.units[f"tank{i}"]._condition_arrays["T"][0]) == \
            pytest.approx(283.15)


def test_set_temperature_clears_compiled_cache(asm1):
    plant = build_bsm1(asm1)
    plant.add_influent("feed", asm1.influent({"SS": 60.0}, Q=18446.0))
    plant._jit_cache["sentinel"] = object()   # pretend a solve was compiled
    plant.set_temperature(15.0)
    assert plant._jit_cache == {}


def test_set_temperature_invalidates_every_compiled_cache(asm1):
    """set_temperature changes the reactor conditions the compiled solves bake
    in, so it must invalidate *all four* solve caches -- not just the forward and
    steady jits. The continuation / arclength kernels were previously left stale
    (they were never in set_temperature's clear list), a silent stale-result bug
    the SolveCache.invalidate() single-point closes."""
    plant = build_bsm1(asm1)
    plant.add_influent("feed", asm1.influent({"SS": 60.0}, Q=18446.0))
    sc = plant._solve_cache
    for cache in (sc.jit, sc.steady_jit, sc.continuation_kernels, sc.arclength_kernels):
        cache["sentinel"] = object()  # pretend each was populated by a prior solve

    plant.set_temperature(15.0)

    assert sc.jit == {}
    assert sc.steady_jit == {}
    assert sc.continuation_kernels == {}
    assert sc.arclength_kernels == {}


def test_set_temperature_leaves_heated_digester_untouched():
    asm1 = bsm2_asm1_model()
    adm1 = aquakin.load_model("adm1")
    plant = build_bsm2(asm1, adm1)
    dig_T = plant.units["digester"].conditions["T"]
    plant.set_temperature(12.0)
    assert plant.units["tank1"].conditions["T"] == pytest.approx(285.15)
    assert plant.units["digester"].conditions["T"] == dig_T  # unchanged (heated)


def test_build_bsm2_defaults_to_15C_bsm2_model():
    """build_bsm2() with no asm1_model defaults to the BSM2-configured (15 degC)
    model, so a temperature-carrying influent is referenced to 15 degC -- not
    the plain 20 degC asm1, which would apply a spurious slowdown on top of the
    already-15 degC bsm2_parameters values. Passing the plain model still gives
    the 20 degC reference."""
    from aquakin.plant.bsm.bsm2 import BSM2_AS_TEMPERATURE_K

    default = build_bsm2()
    tank = default.units["tank1"]
    assert tank.conditions["T"] == pytest.approx(BSM2_AS_TEMPERATURE_K)   # 288.15
    ref_Ts = [ref for (_i, _ln, ref, _c) in tank.model.temperature_corrections]
    assert ref_Ts and all(r == pytest.approx(BSM2_AS_TEMPERATURE_K) for r in ref_Ts)

    plain = build_bsm2(asm1_model=aquakin.load_model("asm1"))
    assert plain.units["tank1"].conditions["T"] == pytest.approx(293.15)  # 20 degC


def test_set_temperature_explicit_units(asm1):
    plant = build_bsm1(asm1)
    plant.set_temperature(14.0, units=["tank1", "tank2"])
    assert plant.units["tank1"].conditions["T"] == pytest.approx(287.15)
    assert plant.units["tank3"].conditions["T"] != pytest.approx(287.15)  # not set


def test_set_temperature_rejects_bad_units(asm1):
    plant = build_bsm1(asm1)
    # An unknown unit name is an UnknownUnitError (KeyError family) -- the same
    # type every other unknown-unit lookup raises; a known unit that cannot take
    # a temperature is a WiringError (ValueError family).
    with pytest.raises(aquakin.UnknownUnitError, match="Unknown unit"):
        plant.set_temperature(10.0, units=["nope"])
    with pytest.raises(aquakin.WiringError, match="does not support"):
        plant.set_temperature(10.0, units=["clarifier"])  # a separator, no T


def _one_tank(asm1, inflow_T):
    """A single ASM1 CSTR on a constant influent at ``inflow_T`` (K, or ``None``
    for a temperature-agnostic influent)."""
    plant = Plant("one-tank", time_unit="d")
    plant.add_unit(CSTRUnit("tank", asm1, volume=1000.0, input_port_names=["inlet"],
                            conditions={"T": 293.15}))
    inf = {"SS": 60.0, "SNH": 30.0, "XB_H": 500.0, "XB_A": 50.0, "SO": 2.0}
    plant.add_influent("feed", InfluentSeries.constant(asm1, Q=1000.0, T=inflow_T, **inf),
                       to="tank.inlet")
    return plant


def test_inflow_temperature_takes_precedence_over_set_temperature(asm1):
    """The precedence the ``set_temperature`` docstring states: a reactor whose
    inflow carries a temperature runs at the inlet temperature, so the static
    ``T`` set on it does not change its RHS; without an inflow temperature the
    static ``T`` drives the kinetics, and a plant set to 15 degC gives exactly the
    RHS of one fed at 15 degC."""
    fed = _one_tank(asm1, 288.15)
    y0 = fed.initial_state()
    fed.set_temperature(10.0)
    d_cold = fed.derivative(y0)
    fed.set_temperature(25.0)
    d_warm = fed.derivative(y0)
    np.testing.assert_array_equal(np.asarray(d_cold), np.asarray(d_warm))

    agnostic = _one_tank(asm1, None)
    agnostic.set_temperature(10.0)
    d_static_cold = agnostic.derivative(y0)
    assert not np.allclose(np.asarray(d_static_cold), np.asarray(d_cold))
    agnostic.set_temperature(15.0)
    np.testing.assert_allclose(np.asarray(agnostic.derivative(y0)), np.asarray(d_cold),
                               rtol=1e-12, atol=0)


# ----- model-mismatch error --------------------------------------------

def test_influent_model_instance_mismatch_is_clear():
    """A different *instance* of the same model gives a 'reuse one object'
    error, not the misleading 'supply a translator'."""
    adm1 = aquakin.load_model("adm1")
    plant = build_bsm2(bsm2_asm1_model(), adm1)
    with pytest.raises(ValueError, match="different \\*instances\\* of the same"):
        # bsm2_asm1_model() builds a fresh instance each call.
        plant.add_influent("feed", bsm2_constant_influent(bsm2_asm1_model()))


def test_genuine_cross_model_still_asks_for_translator(asm1):
    """An influent of a genuinely different model still raises the
    cross-models/translator error (the instances message does not apply)."""
    adm1 = aquakin.load_model("adm1")
    plant = build_bsm1(asm1)
    bad = InfluentSeries(
        t=jnp.array([0.0, 1.0]), Q=jnp.array([1.0, 1.0]),
        C=jnp.tile(adm1.default_concentrations(), (2, 1)), model=adm1)
    with pytest.raises(ValueError, match="crosses models"):
        plant.add_influent("feed", bad)


def test_matched_model_instance_wires_fine(asm1):
    plant = build_bsm1(asm1)
    plant.add_influent("feed", asm1.influent({"SS": 60.0}, Q=18446.0))  # same object
    assert any(c.from_port == "feed" for c in plant.connections)


# ----- temperature propagates around an AUTO-SEEDED recycle loop ----------

def test_temperature_propagates_around_auto_seeded_recycle(asm1):
    """A recycle edge wired with no explicit ``initial_value`` is auto-seeded
    with a zero-flow, temperature-agnostic stream. That seed must not disable
    temperature propagation around the loop: the mixer ignores the zero-flow
    agnostic inlet, so a temperature-carrying influent still reaches the reactor.

    Regression -- the seed's ``T=None`` used to poison the front mixer's heat
    balance (all-inlets-must-carry-T), and because the loop feeds back, the
    ``None`` perpetuated and temperature never propagated (build_bsm2 only
    avoided it by hand-seeding its recycles with a nominal temperature)."""
    plant = Plant("recycle-T", time_unit="d")
    plant.add_unit(MixerUnit("mix", ["fresh", "rec"], asm1))
    plant.add_unit(CSTRUnit("tank", asm1, volume=1000.0, input_port_names=["inlet"],
                            conditions={"T": 293.15}))
    plant.add_unit(RatioSplitter("split", asm1,
                                 output_port_ratios={"out": 0.7, "rec": 0.3}))
    plant.add_influent("feed", InfluentSeries.constant(asm1, SS=60.0, Q=1000.0,
                                                       T=291.0), to="mix.fresh")
    plant.connect("mix", "tank")
    plant.connect("tank", "split")
    plant.connect("split.rec", "mix.rec")          # back-edge: auto-seeded
    # `out` is a free effluent (no sink needed for stream reconstruction).

    y0 = plant.initial_state()
    outs = plant.outputs_at(jnp.asarray(0.0), y0)
    # The mixer's outlet, the reactor's outlet, and the recycled split all carry
    # the influent temperature -- not None, and not collapsed.
    assert outs[("mix", "out")].scalars.get("T") is not None
    assert float(outs[("mix", "out")].scalars["T"]) == pytest.approx(291.0, abs=1e-6)
    assert float(outs[("tank", "out")].scalars["T"]) == pytest.approx(291.0, abs=1e-6)
    assert float(outs[("split", "rec")].scalars["T"]) == pytest.approx(291.0, abs=1e-6)


def test_agnostic_influent_keeps_plant_temperature_agnostic(asm1):
    """The mirror case: with a temperature-agnostic influent the auto-seeded
    recycle loop stays agnostic (no temperature is fabricated)."""
    plant = Plant("recycle-noT", time_unit="d")
    plant.add_unit(MixerUnit("mix", ["fresh", "rec"], asm1))
    plant.add_unit(CSTRUnit("tank", asm1, volume=1000.0, input_port_names=["inlet"],
                            conditions={"T": 293.15}))
    plant.add_unit(RatioSplitter("split", asm1,
                                 output_port_ratios={"out": 0.7, "rec": 0.3}))
    plant.add_influent("feed", InfluentSeries.constant(asm1, SS=60.0, Q=1000.0),
                       to="mix.fresh")            # T=None
    plant.connect("mix", "tank")
    plant.connect("tank", "split")
    plant.connect("split.rec", "mix.rec")

    outs = plant.outputs_at(jnp.asarray(0.0), plant.initial_state())
    assert outs[("mix", "out")].scalars.get("T") is None
    assert outs[("tank", "out")].scalars.get("T") is None


# ----- functional: temperature drives nitrification (slow) ----------------

@pytest.mark.slow
def test_colder_suppresses_nitrification(asm1):
    inf = {"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,
           "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}

    def steady_snh(celsius):
        # The algebraic (PTC) steady state, not a forward run: it converges in
        # under 40 iterations at both temperatures and agrees with integrating
        # to steady state (which stops on a 1e-3 change criterion) to 0.5% at
        # 20 degC and 3% at 10 degC, far inside the margins asserted below.
        plant = build_bsm1(asm1)
        plant.add_influent("feed", asm1.influent(inf, Q=18446.0))
        plant.set_temperature(celsius)
        ss = plant.steady_state()
        assert ss.converged and ss.method == "ptc", celsius
        tank5 = plant.states_by_unit(ss.state)["tank5"]
        return float(tank5[asm1.species_index["SNH"]])   # = effluent (soluble)

    warm = steady_snh(20.0)
    cold = steady_snh(10.0)
    assert warm < 2.0          # warm: nitrified
    assert cold > warm + 5.0   # cold: ammonia breaks through


# ----- a model whose T is in degrees Celsius (#1445) -------------------

_CELSIUS_MODEL = """\
model: {name: celsius_decay}
species:
  - {name: A, units: g/m3, default_concentration: 1.0, phase: soluble}
  - {name: B, units: g/m3, default_concentration: 0.0, phase: soluble}
conditions:
  - {name: T, units: degC, default: 20.0}
reactions:
  - name: decay
    rate: "k * a ** ({T} - 20.0) * [A]"
    parameters:
      k: {value: 0.1, units: 1/d}
      a: {value: 1.07, units: "-"}
    stoichiometry: {A: -1, B: 1}
"""
_K, _A, _Q_OVER_V = 0.1, 1.07, 0.01


@pytest.fixture(scope="module")
def celsius_model(tmp_path_factory):
    path = tmp_path_factory.mktemp("celsius") / "celsius_decay.yaml"
    path.write_text(_CELSIUS_MODEL)
    return aquakin.load_model_from_file(path)


def _celsius_tank(model, *, T_static=15.0, inflow_T=None):
    """One CSTR (V = 100) of ``model`` fed Q = 1 of A = 1; ``T_static`` is in the
    model's units (degC), ``inflow_T`` in degC or ``None``."""
    plant = Plant("celsius-tank", time_unit="d")
    plant.add_unit(CSTRUnit("tank", model, volume=100.0, input_port_names=["inlet"],
                            conditions={"T": T_static}))
    feed = InfluentSeries.constant(model, Q=1.0, T=inflow_T, units={"T": "degC"} if inflow_T is not None else None, A=1.0, B=0.0)
    plant.add_influent("feed", feed, to="tank.inlet")
    return plant


def test_an_sbr_corrects_its_aeration_in_kelvin_while_its_celsius_model_reads_degC(celsius_model):
    """The SBR's aeration correction reads its static temperature in kelvin;
    its model's rate conditions keep the model's own scale (#1445)."""
    sbr = SBRUnit(
        "sbr", celsius_model,
        [SBRPhase("fill", 0.1, feed=True), SBRPhase("react", 0.3), SBRPhase("decant", 0.1, decant=True)],
        full_volume=1000.0, feed_flow=5000.0, decant_flow=5000.0,
        settling=InterfaceSettling(v_settle=400.0, area=200.0), conditions={"T": 15.0}, feed="batch",
    )
    conditions, T = sbr._aeration_conditions({}, None, None)
    assert float(T) == pytest.approx(288.15, rel=1e-15)
    assert float(conditions["T"][0]) == pytest.approx(15.0, rel=1e-13)


def _dA_dt(A, T_celsius):
    """The closed form: dilution of A plus its decay at ``T_celsius``."""
    return _Q_OVER_V * (1.0 - A) - _K * _A ** (T_celsius - 20.0) * A


@pytest.mark.parametrize(("set_to", "inflow"), [(None, None), (25.0, None), (25.0, 30.0)])
def test_a_celsius_model_runs_at_the_plant_temperature_on_its_own_scale(celsius_model, set_to, inflow):
    """The plant keeps temperatures in kelvin; a model whose ``T`` is in degC
    must still see degC: the static 15 degC, a ``set_temperature``, an inlet
    temperature. Handing it kelvin gave a ** 273 (#1445)."""
    plant = _celsius_tank(celsius_model, inflow_T=inflow)
    if set_to is not None:
        plant.set_temperature(set_to)
    T_celsius = inflow if inflow is not None else (set_to if set_to is not None else 15.0)
    y = jnp.asarray([0.6, 0.4])
    d = np.asarray(plant.derivative(y))
    # The plant's flow weighting divides by Q + EPS_Q (1e-12): the inflow term
    # and a mixed inlet temperature are low by ~1e-12 relative, which moves
    # a ** (T - 20) by ~2e-11 at 303 K, and the A + B balance by Q/V * 1e-12.
    np.testing.assert_allclose(d[0], _dA_dt(0.6, T_celsius), rtol=1e-10, atol=0)
    np.testing.assert_allclose(d[0] + d[1], 0.0, rtol=0, atol=1e-13)


def test_the_unit_temperature_parameter_is_kelvin_and_its_gradient_is_the_closed_form(celsius_model):
    """``"tank.T"`` is the static temperature in kelvin whatever the model's
    scale, and the RHS differentiates through the conversion."""
    import jax

    plant = _celsius_tank(celsius_model, T_static=15.0)
    i = plant.parameter_index("tank.T")
    params = plant.parameter_values()
    assert float(params[i]) == pytest.approx(288.15, rel=1e-15)
    y = jnp.asarray([0.6, 0.4])

    def dA(T_kelvin):
        return plant.derivative(y, params.at[i].set(T_kelvin))[0]

    # d/dT of -k a**(T - 273.15 - 20) A, at 288.15 K (15 degC).
    expected = -_K * np.log(_A) * _A ** (15.0 - 20.0) * 0.6
    np.testing.assert_allclose(float(jax.grad(dA)(jnp.asarray(288.15))), expected, rtol=1e-10)


def test_check_units_warns_about_a_model_whose_T_declares_no_temperature_unit(tmp_path, celsius_model):
    """A model whose ``T`` declares a unit that is not a temperature (a model
    without any unit on ``T`` is refused at load) is handed kelvin unannounced;
    one whose ``T`` declares degC gets no such warning."""
    path = tmp_path / "dimensionless_T.yaml"
    path.write_text(_CELSIUS_MODEL.replace("{name: T, units: degC,", "{name: T, units: '-',"))
    report = _celsius_tank(aquakin.load_model_from_file(path)).check_units()
    assert [str(i.detail) for i in report.warnings if "temperature unit" in i.detail] == [
        "its 'T' condition declares no temperature unit ('-'), so the plant hands it the "
        "temperature in kelvin; declare units: 'K' or 'degC' on the condition."
    ]
    assert not [i for i in _celsius_tank(celsius_model).check_units().issues if "temperature unit" in i.detail]


def test_a_unit_refuses_a_static_temperature_on_the_other_scale(celsius_model):
    """The unit's ``conditions`` are on its model's scale: 293.15 given to a
    degC model would run its rates at 293 °C (#1476). Refused, naming the unit;
    the value the message gives builds."""
    with pytest.raises(
        ValueError,
        match=r"CSTRUnit 'tank': condition 'T' \(declared 'degC'\) is in Celsius, but 293\.15 "
        r"reads as kelvin; pass 20(\.0)? for 293\.15 K",
    ):
        _celsius_tank(celsius_model, T_static=293.15)
    assert _celsius_tank(celsius_model, T_static=20.0).units["tank"].static_temperature_K() == pytest.approx(293.15)


def test_set_temperature_refuses_a_value_on_the_other_scale(celsius_model):
    """``Plant.set_temperature`` takes °C and a unit's takes kelvin: 293.15
    passed to the first, or 20 to the second, would set 566 K or -253 °C (#1476)."""
    plant = _celsius_tank(celsius_model)
    with pytest.raises(
        ValueError,
        match=r"Plant\.set_temperature's T is in Celsius, but 293\.15 reads as kelvin; pass 20",
    ):
        plant.set_temperature(293.15)
    with pytest.raises(
        ValueError,
        match=r"CSTRUnit 'tank': set_temperature's temperature is in kelvin, but 20\.0 reads as Celsius",
    ):
        plant.units["tank"].set_temperature(20.0)
    plant.set_temperature(25.0)
    assert plant.units["tank"].conditions["T"] == pytest.approx(25.0)


def test_add_influent_refuses_a_celsius_T_given_as_kelvin(celsius_model):
    """An influent's T is held in kelvin: 15 °C data built without
    ``units={"T": "degC"}`` would feed the plant 15 K (#1476). The series
    refuses it when it is built, before ``add_influent`` is reached (#1556)."""
    plant = Plant("celsius-feed", time_unit="d")
    plant.add_unit(CSTRUnit("tank", celsius_model, volume=100.0, input_port_names=["inlet"], conditions={"T": 15.0}))
    with pytest.raises(ValueError, match=r"the influent's T, without units=\{'T': 'degC'\}, is in kelvin, but 15\.0 reads as Celsius; pass 288\.15"):
        plant.add_influent("feed", InfluentSeries.constant(celsius_model, Q=1.0, T=15.0, A=1.0, B=0.0), to="tank.inlet")
    celsius_feed = InfluentSeries.constant(celsius_model, Q=1.0, T=15.0, units={"T": "degC"}, A=1.0, B=0.0)
    plant.add_influent("feed", celsius_feed, to="tank.inlet")
    assert float(plant.influents["feed"].T[0]) == pytest.approx(288.15)


def test_an_influent_refuses_a_T_on_the_other_scale_from_its_declared_one(celsius_model):
    """An influent's T is kelvin unless ``units`` declares degC: 15 °C data
    built without that would feed the plant 15 K, and 288.15 declared degC
    would be 561 K (#1476). The series refuses either when it is built, so no
    route into a plant (``add_influent`` or assigning ``plant.influents``)
    skips the check; a numeric ``InfluentExpression`` T is checked alike."""
    no_units = r"the influent's T, without units=\{'T': 'degC'\}, is in kelvin, but 15\.0 reads as Celsius; pass 288\.15"
    with pytest.raises(ValueError, match=no_units):
        InfluentSeries.constant(celsius_model, Q=1.0, T=15.0, A=1.0, B=0.0)
    with pytest.raises(ValueError, match=no_units):
        InfluentExpression(celsius_model, Q=1.0, T=15.0, composition={"A": 1.0})
    with pytest.raises(ValueError, match=r"the influent's T is in Celsius, but 288\.15 reads as kelvin; pass 15"):
        InfluentSeries.constant(celsius_model, Q=1.0, T=288.15, units={"T": "degC"}, A=1.0, B=0.0)
    celsius_feed = InfluentSeries.constant(celsius_model, Q=1.0, T=15.0, units={"T": "degC"}, A=1.0, B=0.0)
    assert float(celsius_feed.T[0]) == pytest.approx(288.15)
    assert InfluentExpression(celsius_model, Q=1.0, T=288.15, composition={"A": 1.0}).T == 288.15


def test_a_unit_temperature_parameter_in_celsius_is_refused_and_its_advice_runs(celsius_model):
    """``"tank.T"`` is kelvin whatever the model's scale: a sweep setting it to 15
    ran the kinetics at 15 K (#1591). Refused when a solve receives it; the
    advised 298.15 K runs the model at 25 °C, the closed form's rate."""
    plant = _celsius_tank(celsius_model)
    i = plant.parameter_index("tank.T")
    params = plant.parameter_values()
    message = r"the plant parameter 'tank\.T' is in kelvin, but 25\.0 reads as Celsius; pass 298\.15 for 25 °C"
    with pytest.raises(ValueError, match=message):
        plant.solve((0.0, 1.0), params=params.at[i].set(25.0))
    with pytest.raises(ValueError, match=message):
        plant.derivative(jnp.asarray([0.6, 0.4]), params.at[i].set(25.0))
    d = np.asarray(plant.derivative(jnp.asarray([0.6, 0.4]), params.at[i].set(298.15)))
    np.testing.assert_allclose(d[0], _dA_dt(0.6, 25.0), rtol=1e-10, atol=0)


def test_an_influent_temperature_expression_is_checked_built_and_at_a_runs_constants(celsius_model):
    """An ``InfluentExpression`` T written as an expression is read at ``t = 0`` on
    its declared scale when built, and again at the constants a run's
    parameters set (#1591); the advised value builds and its stream is in kelvin."""
    no_units = r"T, without units=\{'T': 'degC'\}, is in kelvin, but 15\.0 reads as Celsius; pass 288\.15"
    with pytest.raises(ValueError, match="the influent's " + no_units):
        InfluentExpression(celsius_model, Q=1.0, T="15 + 2*sin(2*pi*t)", composition={"A": 1.0})
    built = InfluentExpression(celsius_model, Q=1.0, T="288.15 + 2*sin(2*pi*t)", composition={"A": 1.0})
    assert float(built.at(0.25).scalars["T"]) == pytest.approx(290.15, rel=1e-14)

    feed = InfluentExpression(
        celsius_model, Q=1.0, T="T_in", constants={"T_in": 15.0}, units={"T": "degC"},
        composition={"A": 1.0},
    )
    plant = Plant("celsius-feed", time_unit="d")
    plant.add_unit(CSTRUnit("tank", celsius_model, volume=100.0, input_port_names=["inlet"], conditions={"T": 15.0}))
    plant.add_influent("feed", feed, to="tank.inlet")
    params = plant.parameter_values()
    i = plant.parameter_index("feed.T_in")
    with pytest.raises(
        ValueError,
        match=r"influent 'feed' \(at these parameters\): T is in Celsius, but 288\.15 reads as kelvin; pass 15",
    ):
        plant.solve((0.0, 1.0), params=params.at[i].set(288.15))
    y = jnp.asarray([0.6, 0.4])
    d = np.asarray(plant.derivative(y, params.at[i].set(25.0)))
    np.testing.assert_allclose(d[0], _dA_dt(0.6, 25.0), rtol=1e-10, atol=0)


def test_a_traced_temperature_parameter_is_not_checked(celsius_model):
    """Under a trace the values are unknown, so the check passes them: a
    gradient through a Celsius-sized ``"tank.T"`` is the closed form's, at 15 K."""
    import jax

    plant = _celsius_tank(celsius_model)
    i = plant.parameter_index("tank.T")
    params = plant.parameter_values()
    y = jnp.asarray([0.6, 0.4])
    got = jax.grad(lambda T: plant.derivative(y, params.at[i].set(T))[0])(jnp.asarray(15.0))
    expected = -_K * np.log(_A) * _A ** (15.0 - 273.15 - 20.0) * 0.6
    np.testing.assert_allclose(float(got), expected, rtol=1e-10)
