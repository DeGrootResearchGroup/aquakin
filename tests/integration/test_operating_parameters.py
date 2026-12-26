"""A unit's operating settings are plant parameters, ``"<unit>.<setting>"``.

A unit names the settings that are parameters in
``FlowParameterized.parameter_settings``; the plant seeds each one's slot with
the setting and the unit reads the live value from the parameter vector. For
every such unit the plant here is built twice: once at the setting's value and
once at another. Setting the parameter of the first to the other value must give
exactly the right-hand side and the streams of the second (so the parameter is
read everywhere the setting was), and the derivative with respect to it must
equal a central finite difference.

The closed-form tests below then follow three of them through a steady state:
the MBR's wasting flow (its SRT), a DO controller's setpoint and a fixed dose
flow.
"""

from dataclasses import dataclass, field, replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import (
    ADM1DigesterUnit,
    Aeration,
    ChlorineContactUnit,
    CSTRUnit,
    DosingUnit,
    ExpressionController,
    HeadspaceDigesterUnit,
    HeatBalanceTemperature,
    HydraulicDelayUnit,
    IdealClarifier,
    IdealThickener,
    IFASUnit,
    InterfaceSettling,
    MBRUnit,
    PIController,
    Plant,
    PlantSensitivitySettings,
    PrimaryClarifier,
    Reagent,
    SBRAeration,
    SBRPhase,
    SBRUnit,
    Sensor,
    StorageTank,
    TakacsClarifier,
    UVUnit,
    storage_report,
)
from aquakin.plant.dosing import dose_flow_series
from aquakin.plant.influent import InfluentExpression, InfluentSeries
from aquakin.plant.mixer import RatioSplitter
from aquakin.plant.results import PlantSolution
from tests.helpers import constant_feed

T_REF = {"T": 293.15}


def _plant(model, unit, to, *downstream, connect=(), C=(1.0, 2.0)):
    """A plant on the seconds clock: ``unit`` fed ``Q = 10`` of ``C`` on ``to``,
    then the ``downstream`` units wired by ``connect``."""
    plant = Plant("p", time_unit="s")
    plant.add_unit(unit)
    for d in downstream:
        plant.add_unit(d)
    for src, dst in connect:
        plant.connect(src, dst)
    plant.add_influent("feed", constant_feed(model, Q=10.0, C=C), to=to)
    return plant


def _tank(model, aeration=None):
    return CSTRUnit(
        name="tank",
        model=model,
        volume=100.0,
        input_port_names=["inlet"],
        conditions=T_REF,
        aeration=aeration,
    )


def _mbr(m, **s):
    unit = MBRUnit(
        name="mbr",
        model=m,
        conditions=T_REF,
        particulate_species=["B"],
        initial_fouling=0.3,
        **{
            "volume": 100.0,
            "waste_flow": 2.0,
            "rejection": 0.999,
            "membrane_area": 5.0,
            "fouling_rate": 0.1,
            "fouling_relax": 0.05,
            **s,
        },
    )
    return _plant(m, unit, "mbr.feed")


# The PI tuning these seconds-clock loops were written for, the BSM2 numbers
# read per second; given, since a default is now per day on any clock (#1590).
_PER_SECOND_LOOP = dict(Kp=25.0, Ti=0.002, Tt=0.001, kla_offset=120.0, kla_max=360.0)


def _do_loop(m, do_setpoint=2.0, **pi):
    aeration = Aeration(species="A", do_setpoint=do_setpoint, do_sat=4.0, **{**_PER_SECOND_LOOP, **pi})
    plant = Plant("p", time_unit="s")
    plant.add_unit(_tank(m, aeration))
    plant.add_influent("feed", constant_feed(m), to="tank.inlet")
    return plant


def _saturated_loop_state(plant):
    """The DO loop with its integral far above the kLa bound, so the output
    saturates and the anti-windup term (and so ``Tt``) acts."""
    return plant.initial_state().at[-1].set(1000.0)


def _law_loop(m, **constants):
    """A tank whose kLa an expression controller sets from its ``A``."""
    plant = Plant("p", time_unit="s")
    plant.add_unit(_tank(m, Aeration(species="A", kla_signal="kla", do_sat=4.0)))
    plant.add_unit(
        ExpressionController(
            "ctrl",
            model=m,
            signal_name="kla",
            law="clip(offset + Kp*(sp - [A]), 0, 10)",
            constants={"Kp": 40.0, "sp": 1.0, "offset": 0.3, **constants},
        )
    )
    plant.connect("tank.out", "ctrl.measured")
    plant.add_influent("feed", constant_feed(m), to="tank.inlet")
    return plant


def _pi_loop(m, **pi):
    """A tank whose kLa a PI controller without anti-windup sets from its ``A``."""
    plant = Plant("p", time_unit="s")
    plant.add_unit(_tank(m, Aeration(species="A", kla_signal="kla", do_sat=4.0)))
    tuning = {"setpoint": 1.0, "Kp": 40.0, "Ti": 0.003, "Tt": 0.002, "offset": 0.3, **pi}
    plant.add_unit(
        PIController(
            name="pi",
            model=m,
            measured_species="A",
            out_min=0.0,
            out_max=10.0,
            signal_name="kla",
            use_antiwindup=False,
            **tuning,
        )
    )
    plant.connect("tank.out", "pi.measured")
    plant.add_influent("feed", constant_feed(m), to="tank.inlet")
    return plant


def _sensor_loop(m, tau=2.0):
    """A tank's ``A`` read by a two-lag sensor of time constant ``tau``."""
    plant = Plant("p", time_unit="s")
    plant.add_unit(_tank(m))
    plant.add_unit(Sensor("probe", model=m, measured="A", signal_name="a_meas", tau=tau, order=2))
    plant.connect("tank.out", "probe.measured")
    plant.add_influent("feed", constant_feed(m), to="tank.inlet")
    return plant


def _sensor_loop_state(plant):
    """Lags apart from the tank and from each other, so both lag rates act."""
    return plant.initial_state().at[-2:].set(jnp.asarray([0.3, 0.1]))


def _law_loop_state(plant):
    """``A = 0.9``: the law's output, 4.3, is inside its clip, so every constant acts."""
    return plant.initial_state().at[0].set(0.9)


def _dose(m, **s):
    unit = DosingUnit("dose", Reagent.from_species(m, A=5.0), **s)
    return _plant(m, unit, "dose.in", _tank(m), connect=[("dose.out", "tank.inlet")])


def _fixed_dose(m, flow=0.5):
    return _dose(m, flow=flow)


def _feedback_dose(m, setpoint=0.4):
    # The dosing PI tuning this seconds-clock case was written for, given (#1590).
    tuning = dict(Kp=1.0, Ti=0.05, Tt=0.02, flow_max=1.0e6)
    return _dose(m, setpoint=setpoint, measured_species="A", sensor="tank", **tuning)


def _storage(m, **s):
    return _plant(m, StorageTank("store", m, **{"volume": 50.0, **s}), "store.in")


def _fixed_release(m, output_flow=7.0):
    return _storage(m, output_flow=output_flow)


def _level_control(m, **s):
    return _storage(m, **{"level_setpoint": 20.0, "level_gain": 0.5, "output_flow_bias": 8.0, **s})


def _uv(m, intensity=3.5):
    unit = UVUnit("uv", m, volume=1.0, intensity=intensity, d10=6.0, inlet_density=1.0e6)
    return _plant(m, unit, "uv.in")


def _chlorine(m, dose=2.0):
    unit = ChlorineContactUnit(
        "cl", m, volume=10.0, dose=dose, ct_per_log=1.0, decay_rate=0.01, initial_residual=0.5
    )
    return _plant(m, unit, "cl.in")


def _thickener(m, **s):
    unit = IdealThickener(
        "thick",
        m,
        settling_species=("B",),
        tss_species=("B",),
        tss_factor=1.0,
        **{"target_tss_percent": 0.01, "tss_removal_percent": 98.0, **s},
    )
    return _plant(m, unit, "thick.inlet")


def _clarifier(m, capture_efficiency=0.9):
    unit = IdealClarifier(
        "clar",
        m,
        underflow_Q=2.0,
        capture_efficiency=capture_efficiency,
        particulate_species=["B"],
    )
    return _plant(m, unit, "clar.inlet")


def _delay(m, tau=0.5):
    return _plant(m, HydraulicDelayUnit("delay", m, tau=tau, initial_flow=5.0), "delay.in")


def _digester(core, T=308.15, **s):
    unit = HeadspaceDigesterUnit(
        name="dig",
        model=core,
        conditions={"T": T, "pH": 7.1},
        **{"volume": 2000.0, "gas_volume": 200.0, "kla": 200.0, "k_p": 5.0e4, **s},
    )
    plant = Plant("p", time_unit="d")
    plant.add_unit(unit)
    feed = core.default_concentrations()
    plant.add_influent(
        "feed",
        InfluentSeries(
            t=jnp.asarray([0.0, 10.0]),
            Q=jnp.asarray([100.0, 100.0]),
            C=jnp.stack([feed, feed]),
            model=core,
        ),
        to="dig.inlet",
    )
    return plant


def _digester_state(plant):
    """The digester's default state with a headspace above the vent pressure
    (about 1.2 bar), so the biogas outflow (and so ``k_p``) is live."""
    y = plant.initial_state()
    n_gas = plant.units["dig"].state_size - plant.units["dig"].model.n_species
    return y.at[-n_gas:].set(200.0)


def _aerated(m, **a):
    """The tank aerated on ``A`` at a fixed kLa, with ``alpha`` and ``beta`` off 1."""
    aeration = Aeration(species="A", **{"kla": 0.3, "do_sat": 4.0, "alpha": 0.8, "beta": 0.95, **a})
    plant = Plant("p", time_unit="s")
    plant.add_unit(_tank(m, aeration))
    plant.add_influent("feed", constant_feed(m), to="tank.inlet")
    return plant


def _primary(m, **s):
    """A primary clarifier with an HRT of 2 d (the feed is 10 m3/s), where its
    removal fraction is inside its clip, so ``f_corr`` and ``f_X`` act."""
    unit = PrimaryClarifier(
        name="primary",
        model=m,
        settling_species=("B",),
        **{"volume": 10.0 * 2 * 86400.0, "f_PS": 0.2, "f_corr": 0.65, "f_X": 0.85, **s},
    )
    return _plant(m, unit, "primary.inlet")


def _ratio(m, a=0.3):
    unit = RatioSplitter(name="split", model=m, output_port_ratios={"a": a, "b": 1.0 - a})
    return _plant(m, unit, "split.in")


def _takacs(asm1, underflow_Q=18000.0, constants=None, **settling):
    """A Takács settler on the day clock fed mixed liquor, with the BSM
    settling parameters but those given."""
    from aquakin.plant.takacs import _BSM1_TAKACS_DEFAULTS

    unit = TakacsClarifier(
        name="settler",
        model=asm1,
        area=1500.0,
        height=4.0,
        underflow_Q=underflow_Q,
        settling_params={**_BSM1_TAKACS_DEFAULTS, **settling},
        constants=constants or {},
    )
    plant = Plant("p", time_unit="d")
    plant.add_unit(unit)
    feed = InfluentSeries.constant(asm1, XS=200.0, XI=1000.0, XB_H=2000.0, Q=36000.0)
    plant.add_influent("feed", feed, to="settler.inlet")
    return plant


def _takacs_state(plant):
    """A blanket of layer TSS from thick at the bottom to dilute at the top,
    each layer in a different settling regime; the layer at 700 g/m3 is near
    the velocity's peak, where ``vmax`` caps it."""
    unit = plant.units["settler"]
    factors = unit._factors_arr
    tss = jnp.asarray([8000.0, 4000.0, 2000.0, 1200.0, 700.0, 500.0, 300.0, 100.0, 30.0, 5.0])
    layers = tss[:, None] * jnp.ones((1, factors.shape[0])) / jnp.sum(factors)
    return layers.reshape(-1)


def _aerated_sbr(m, **s):
    """A continuously fed SBR aerating ``A`` in its react phase, with ``alpha``
    and ``beta`` off 1."""
    react_kla = s.pop("react_kla", 2.0)
    aeration = SBRAeration(alpha=s.pop("alpha", 0.8), beta=s.pop("beta", 0.95))
    phases = [
        SBRPhase("fill", 5.0, feed=True),
        SBRPhase("react", 10.0, kla=react_kla),
        SBRPhase("settle", 5.0, settle=True),
        SBRPhase("decant", 5.0, decant=True),
        SBRPhase("idle", 2.0),
    ]
    sbr = SBRUnit(
        "sbr",
        m,
        phases,
        **{
            "full_volume": 100.0,
            "feed_flow": None,
            "decant_flow": 10.0,
            "settling": InterfaceSettling(v_settle=2.0, area=10.0, remix_rate=1.0),
            "particulate_species": ["B"],
            "initial_fraction": 0.5,
            "conditions": T_REF,
            "feed": "continuous",
            "oxygen_species": "A",
            "do_sat": 4.0,
            "aeration": aeration,
            **s,
        },
    )
    plant = Plant("p", time_unit="s")
    plant.add_unit(sbr)
    plant.add_influent(
        "feed", InfluentExpression(m, Q=50.0 / 27.0, composition={"A": 1.0}), to="sbr.feed"
    )
    return plant


def _asm1_tank(asm1, influent_T, T=293.15, T_offset=0.0):
    """An unaerated ASM1 tank on the day clock at static ``T``, fed mixed liquor
    at ``influent_T + T_offset`` (no temperature when ``influent_T`` is None)."""
    plant = Plant("p", time_unit="d")
    plant.add_unit(
        CSTRUnit(
            name="tank", model=asm1, volume=1000.0, input_port_names=["inlet"], conditions={"T": T}
        )
    )
    temperature = {} if influent_T is None else {"T": influent_T + T_offset}
    feed = InfluentSeries.constant(asm1, SS=60.0, SNH=30.0, XB_H=500.0, Q=5000.0, **temperature)
    plant.add_influent("feed", feed, to="tank.inlet")
    return plant


def _pattern_tank(asm1, Q0=5000.0, A=0.3, SNH0=30.0, T_offset=0.0):
    """The tank of :func:`_asm1_tank` fed a diurnal pattern whose numbers are
    the influent's named constants, at ``293.15 + T_offset``."""
    plant = Plant("p", time_unit="d")
    plant.add_unit(
        CSTRUnit(
            name="tank", model=asm1, volume=1000.0, input_port_names=["inlet"],
            conditions={"T": 293.15},
        )
    )
    feed = InfluentExpression(
        asm1,
        Q="Q0*(1 + A*sin(2*pi*t))",
        composition={"SS": 60.0, "SNH": "SNH0", "XB_H": 500.0},
        T=293.15 + T_offset,
        constants={"Q0": Q0, "A": A, "SNH0": SNH0},
    )
    plant.add_influent("feed", feed, to="tank.inlet")
    return plant


def _mbr_state(plant):
    """The unit's default state with solids ``B = 2`` held (so an MBR's
    ``rejection`` and a primary clarifier's removal act)."""
    return plant.initial_state().at[1].set(2.0)


@dataclass
class Case:
    """One unit: its plant ``build(model, **settings)``, the names of the
    plant's operating parameters, and for each parameter the setting the plant
    is rebuilt with and a second value for it."""

    build: object
    names: list
    changes: dict  # parameter name -> (setting keyword, other value)
    model: str = "simple_model"
    times: tuple = (0.0,)
    state: object = None
    extra: dict = field(default_factory=dict)
    # Parameters that are there but move nothing in this plant: a static
    # temperature where the model's rates do not depend on it, or where the
    # inflow carries the temperature.
    inert: tuple = ()


CASES = {
    "aerated_tank": Case(
        _aerated,
        ["tank.kla", "tank.alpha", "tank.beta", "tank.do_sat", "tank.T"],
        {
            "tank.kla": ("kla", 0.5),
            "tank.alpha": ("alpha", 0.6),
            "tank.beta": ("beta", 0.9),
            "tank.do_sat": ("do_sat", 5.0),
        },
        inert=("tank.T",),
    ),
    "primary_clarifier": Case(
        _primary,
        ["primary.f_PS", "primary.f_corr", "primary.f_X"],
        {"primary.f_corr": ("f_corr", 0.7), "primary.f_X": ("f_X", 0.8)},
        state=_mbr_state,  # solids B = 2 held, so the removal acts
    ),
    "ratio_splitter": Case(_ratio, ["split.a"], {"split.a": ("a", 0.5)}),
    "takacs": Case(
        _takacs,
        [
            "settler.underflow_Q",
            "settler.v0",
            "settler.vmax",
            "settler.rh",
            "settler.rp",
            "settler.fns",
        ],
        {
            "settler.v0": ("v0", 400.0),
            "settler.vmax": ("vmax", 200.0),
            "settler.rh": ("rh", 0.0005),
            "settler.rp": ("rp", 0.003),
            "settler.fns": ("fns", 0.003),
        },
        model="asm1",
        state=_takacs_state,
    ),
    # The fill (t = 1), react (t = 10) and decant (t = 22) phases.
    "aerated_sbr": Case(
        _aerated_sbr,
        ["sbr.decant_flow", "sbr.do_sat", "sbr.T", "sbr.react.kla", "sbr.alpha", "sbr.beta"],
        {
            "sbr.do_sat": ("do_sat", 5.0),
            "sbr.react.kla": ("react_kla", 3.0),
            "sbr.alpha": ("alpha", 0.6),
            "sbr.beta": ("beta", 0.9),
        },
        model="sbr_model",
        times=(1.0, 10.0, 22.0),
        inert=("sbr.T",),
    ),
    "mbr": Case(
        _mbr,
        [
            "mbr.fouling_rate",
            "mbr.fouling_relax",
            "mbr.waste_flow",
            "mbr.rejection",
            "mbr.membrane_area",
            "mbr.T",
        ],
        {
            "mbr.waste_flow": ("waste_flow", 3.0),
            "mbr.rejection": ("rejection", 0.9),
            "mbr.membrane_area": ("membrane_area", 8.0),
            "mbr.fouling_rate": ("fouling_rate", 0.3),
            "mbr.fouling_relax": ("fouling_relax", 0.2),
        },
        state=_mbr_state,
        inert=("mbr.T",),
    ),
    "do_setpoint": Case(
        _do_loop,
        [
            "tank.alpha",
            "tank.beta",
            "tank.do_sat",
            "tank.T",
            "tank_aeration.setpoint",
            "tank_aeration.Kp",
            "tank_aeration.Ti",
            "tank_aeration.Tt",
            "tank_aeration.offset",
        ],
        {
            "tank_aeration.setpoint": ("do_setpoint", 2.5),
            "tank_aeration.Kp": ("Kp", 30.0),
            "tank_aeration.Ti": ("Ti", 0.003),
            "tank_aeration.Tt": ("Tt", 0.002),
            "tank_aeration.offset": ("kla_offset", 100.0),
        },
        inert=("tank.T",),
        state=_saturated_loop_state,
    ),
    "expression_controller": Case(
        _law_loop,
        ["tank.alpha", "tank.beta", "tank.do_sat", "tank.T", "ctrl.Kp", "ctrl.sp", "ctrl.offset"],
        {"ctrl.Kp": ("Kp", 30.0), "ctrl.sp": ("sp", 1.2), "ctrl.offset": ("offset", 0.5)},
        inert=("tank.T",),
        state=_law_loop_state,
    ),
    "pi_without_antiwindup": Case(
        _pi_loop,
        ["tank.alpha", "tank.beta", "tank.do_sat", "tank.T", "pi.setpoint", "pi.Kp", "pi.Ti", "pi.offset"],
        {
            "pi.Kp": ("Kp", 30.0),
            "pi.Ti": ("Ti", 0.004),
            "pi.setpoint": ("setpoint", 1.2),
            "pi.offset": ("offset", 0.5),
        },
        inert=("tank.T",),
        state=_law_loop_state,
    ),
    "sensor": Case(
        _sensor_loop,
        ["tank.T", "probe.tau"],
        {"probe.tau": ("tau", 3.0)},
        inert=("tank.T",),
        state=_sensor_loop_state,
    ),
    "fixed_dose": Case(
        _fixed_dose, ["dose.flow", "tank.T"], {"dose.flow": ("flow", 0.8)}, inert=("tank.T",)
    ),
    "feedback_dose": Case(
        _feedback_dose,
        [
            "tank.T",
            "dose_dosing.setpoint",
            "dose_dosing.Kp",
            "dose_dosing.Ti",
            "dose_dosing.Tt",
            "dose_dosing.offset",
        ],
        {"dose_dosing.setpoint": ("setpoint", 0.6)},
        inert=("tank.T",),
    ),
    "fixed_release": Case(
        _fixed_release, ["store.output_flow"], {"store.output_flow": ("output_flow", 9.0)}
    ),
    "level_control": Case(
        _level_control,
        ["store.level_setpoint", "store.level_gain", "store.output_flow_bias"],
        {
            "store.level_setpoint": ("level_setpoint", 22.0),
            "store.level_gain": ("level_gain", 0.7),
            "store.output_flow_bias": ("output_flow_bias", 9.0),
        },
    ),
    "uv": Case(_uv, ["uv.intensity"], {"uv.intensity": ("intensity", 5.0)}),
    "chlorine": Case(_chlorine, ["cl.dose"], {"cl.dose": ("dose", 3.0)}),
    "thickener": Case(
        _thickener,
        ["thick.target_tss_percent", "thick.tss_removal_percent"],
        {
            "thick.target_tss_percent": ("target_tss_percent", 0.02),
            "thick.tss_removal_percent": ("tss_removal_percent", 90.0),
        },
    ),
    "ideal_clarifier": Case(
        _clarifier,
        ["clar.underflow_Q", "clar.capture_efficiency"],
        {"clar.capture_efficiency": ("capture_efficiency", 0.8)},
    ),
    "delay": Case(_delay, ["delay.tau"], {"delay.tau": ("tau", 0.25)}),
    "headspace_digester": Case(
        _digester,
        ["dig.kla", "dig.k_p", "dig.T"],
        {"dig.kla": ("kla", 150.0), "dig.k_p": ("k_p", 3.0e4), "dig.T": ("T", 303.15)},
        model="plantwide_core",
        state=_digester_state,
    ),
    # The fill (t = 1) and decant (t = 22) phases of the small SBR's cycle.
    "sbr_storage": Case(
        None,
        ["sbr.feed_flow", "sbr.decant_flow", "sbr.T"],
        {"sbr.feed_flow": ("feed_flow", 12.0), "sbr.decant_flow": ("decant_flow", 8.0)},
        model="sbr_model",
        times=(1.0, 22.0),
        inert=("sbr.T",),
    ),
    # ASM1's rates depend on temperature: a tank fed no temperature runs at its
    # own T; fed one, at the influent's, shifted by its offset.
    "reactor_T": Case(
        lambda asm1, **s: _asm1_tank(asm1, influent_T=None, **s),
        ["tank.T"],
        {"tank.T": ("T", 288.15)},
        model="asm1",
    ),
    "influent_T": Case(
        lambda asm1, **s: _asm1_tank(asm1, influent_T=293.15, **s),
        ["tank.T", "feed.T_offset"],
        {"feed.T_offset": ("T_offset", -5.0)},
        model="asm1",
        inert=("tank.T",),
    ),
    # An influent's named constants follow its temperature offset; the
    # amplitude moves nothing at t = 0, where the sine is 0.
    "influent_constants": Case(
        _pattern_tank,
        ["tank.T", "feed.T_offset", "feed.Q0", "feed.A", "feed.SNH0"],
        {
            "feed.T_offset": ("T_offset", -5.0),
            "feed.Q0": ("Q0", 4000.0),
            "feed.A": ("A", 0.1),
            "feed.SNH0": ("SNH0", 20.0),
        },
        model="asm1",
        times=(0.0, 0.25),
        inert=("tank.T",),
    ),
}


# A unit built with ``size_parameters=True`` makes its sizes parameters too.
# Each plant below is one such unit fed as above.


def _sized_tank(m, volume=100.0):
    unit = CSTRUnit(
        name="tank",
        model=m,
        volume=volume,
        input_port_names=["inlet"],
        conditions=T_REF,
        size_parameters=True,
    )
    return _plant(m, unit, "tank.inlet")


def _sized_ifas(asm1, **s):
    """An aerated IFAS tank on the day clock with its carrier fill and surface
    area as parameters, so the biofilm's exchange with the bulk moves with them."""
    sizes = {"volume": 1000.0, "fill_fraction": 0.4, "specific_surface_area": 500.0, **s}
    unit = IFASUnit(
        name="ifas",
        model=asm1,
        input_port_names=["in"],
        biofilm_thickness=5e-4,
        n_layers=4,
        aeration=Aeration(kla=240.0),
        conditions={"T": 293.15},
        size_parameters=True,
        **sizes,
    )
    plant = Plant("p", time_unit="d")
    plant.add_unit(unit)
    feed = InfluentSeries.constant(asm1, SS=60.0, SNH=30.0, XB_H=500.0, Q=5000.0)
    plant.add_influent("feed", feed, to="ifas.in")
    return plant


def _ifas_film_state(plant):
    """The film at half the bulk concentrations, so the bulk and the film
    exchange across the carrier surface (and so ``fill_fraction`` and
    ``specific_surface_area`` act)."""
    y = plant.initial_state()
    n = plant.units["ifas"].model.n_species
    return y.at[n:].multiply(0.5)


def _sized_adm1(adm1, volume=3400.0):
    """An ADM1 digester whose liquid volume sets the model's ``V_liq``."""
    unit = ADM1DigesterUnit(
        name="dig",
        model=adm1,
        volume=volume,
        conditions={"T": 308.15},
        input_port_names=["feed"],
        size_parameters=True,
    )
    plant = Plant("p", time_unit="d")
    plant.add_unit(unit)
    feed = adm1.default_concentrations() * 1.5
    plant.add_influent(
        "feed",
        InfluentSeries(
            t=jnp.asarray([0.0, 10.0]), Q=jnp.asarray([170.0, 170.0]),
            C=jnp.stack([feed, feed]), model=adm1,
        ),
        to="dig.feed",
    )
    return plant


def _sized_takacs(asm1, area=1500.0, height=4.0):
    from aquakin.plant.takacs import _BSM1_TAKACS_DEFAULTS

    unit = TakacsClarifier(
        name="settler",
        model=asm1,
        area=area,
        height=height,
        underflow_Q=18000.0,
        settling_params=dict(_BSM1_TAKACS_DEFAULTS),
        size_parameters=True,
    )
    plant = Plant("p", time_unit="d")
    plant.add_unit(unit)
    feed = InfluentSeries.constant(asm1, XS=200.0, XI=1000.0, XB_H=2000.0, Q=36000.0)
    plant.add_influent("feed", feed, to="settler.inlet")
    return plant


def _heat_balanced_tank(asm1, volume=1000.0):
    """A sized ASM1 tank whose temperature is a heat-balance state, fed at
    283.15 K from a tank held at 293.15 K: its ``V dT/dt`` reads the volume."""
    plant = Plant("p", time_unit="d").set_temperature_model(HeatBalanceTemperature())
    plant.add_unit(
        CSTRUnit(
            name="tank",
            model=asm1,
            volume=volume,
            input_port_names=["inlet"],
            conditions={"T": 293.15},
            size_parameters=True,
        )
    )
    feed = InfluentSeries.constant(asm1, SS=60.0, SNH=30.0, XB_H=500.0, Q=5000.0, T=283.15)
    plant.add_influent("feed", feed, to="tank.inlet")
    return plant


SIZE_CASES = {
    "cstr_size": Case(_sized_tank, ["tank.volume", "tank.T"], {"tank.volume": ("volume", 80.0)},
                      inert=("tank.T",)),
    "mbr_size": Case(
        lambda m, **s: _mbr(m, size_parameters=True, **s),
        ["mbr.fouling_rate", "mbr.fouling_relax", "mbr.waste_flow", "mbr.rejection",
         "mbr.membrane_area", "mbr.volume", "mbr.T"],
        {"mbr.volume": ("volume", 80.0)},
        state=_mbr_state,
        inert=("mbr.T",),
    ),
    "primary_size": Case(
        lambda m, **s: _primary(m, size_parameters=True, **s),
        ["primary.f_PS", "primary.f_corr", "primary.f_X", "primary.volume"],
        {"primary.volume": ("volume", 1.5e6)},
        state=_mbr_state,
    ),
    # The volume only sets the full and empty levels, which gate the flows by a
    # step: no derivative, but at 26 m3 the held 25 m3 is above the full level
    # (0.9 of it) while the release, 7, is below the inflow, so the tank bypasses.
    "storage_size": Case(
        lambda m, **s: _storage(m, output_flow=7.0, size_parameters=True, **s),
        ["store.output_flow", "store.volume"],
        {"store.volume": ("volume", 26.0)},
        inert=("store.volume",),
    ),
    "uv_size": Case(
        lambda m, volume=1.0: _plant(
            m,
            UVUnit("uv", m, volume=volume, intensity=3.5, d10=6.0, inlet_density=1.0e6,
                   size_parameters=True),
            "uv.in",
        ),
        ["uv.intensity", "uv.volume"],
        {"uv.volume": ("volume", 1.5)},
    ),
    "chlorine_size": Case(
        lambda m, volume=10.0: _plant(
            m,
            ChlorineContactUnit("cl", m, volume=volume, dose=2.0, ct_per_log=1.0,
                                decay_rate=0.01, initial_residual=0.5, size_parameters=True),
            "cl.in",
        ),
        ["cl.dose", "cl.volume"],
        {"cl.volume": ("volume", 15.0)},
    ),
    "headspace_size": Case(
        lambda core, **s: _digester(core, size_parameters=True, **s),
        ["dig.kla", "dig.k_p", "dig.volume", "dig.gas_volume", "dig.T"],
        {"dig.volume": ("volume", 2500.0), "dig.gas_volume": ("gas_volume", 150.0)},
        model="plantwide_core",
        state=_digester_state,
    ),
    "adm1_size": Case(
        _sized_adm1, ["dig.volume", "dig.T"], {"dig.volume": ("volume", 3000.0)}, model="adm1"
    ),
    "takacs_size": Case(
        _sized_takacs,
        ["settler.underflow_Q", "settler.v0", "settler.vmax", "settler.rh", "settler.rp",
         "settler.fns", "settler.area", "settler.height"],
        {"settler.area": ("area", 1200.0), "settler.height": ("height", 3.5)},
        model="asm1",
        state=_takacs_state,
    ),
    "ifas_size": Case(
        _sized_ifas,
        ["ifas.kla", "ifas.alpha", "ifas.beta", "ifas.do_sat", "ifas.volume",
         "ifas.fill_fraction", "ifas.specific_surface_area", "ifas.T"],
        {
            "ifas.volume": ("volume", 1200.0),
            "ifas.fill_fraction": ("fill_fraction", 0.3),
            "ifas.specific_surface_area": ("specific_surface_area", 400.0),
        },
        model="asm1",
        state=_ifas_film_state,
    ),
    "heat_balance_size": Case(
        _heat_balanced_tank,
        ["tank.volume", "tank.T", "feed.T_offset"],
        {"tank.volume": ("volume", 800.0)},
        model="asm1",
        # The tank runs at its heat-balance temperature, not its static T.
        inert=("tank.T",),
    ),
}
CASES.update(SIZE_CASES)


# A setting written as an expression whose numbers are named constants: each
# constant is the parameter "<unit>.<name>". The cases rebuild the unit with
# the constant's other value, at a time where the expression's terms in t act.
SCHEDULE = "Q0 + A*sin(2*pi*t)"


def _scheduled_clarifier(m, Q0=2.0, A=0.5):
    unit = IdealClarifier(
        "clar",
        m,
        underflow_Q=SCHEDULE,
        capture_efficiency=0.9,
        particulate_species=["B"],
        constants={"Q0": Q0, "A": A},
    )
    return _plant(m, unit, "clar.inlet")


def _scheduled_splitter(m, Q0=3.0, A=0.5):
    from aquakin.plant.mixer import SetpointSplitter

    unit = SetpointSplitter(
        name="split",
        model=m,
        output_port_flows={"a": "Q0*(1 + A*t)"},
        remainder_port="b",
        constants={"Q0": Q0, "A": A},
    )
    return _plant(m, unit, "split.in")


def _scheduled_threshold(m, Q0=6.0, A=1.0):
    from aquakin.plant.mixer import ThresholdSplitter

    unit = ThresholdSplitter(
        name="split",
        model=m,
        threshold="Q0 + A*t",
        threshold_port="over",
        remainder_port="under",
        constants={"Q0": Q0, "A": A},
    )
    return _plant(m, unit, "split.in")


CONSTANT_CASES = {
    "ideal_clarifier_constants": Case(
        _scheduled_clarifier,
        ["clar.capture_efficiency", "clar.Q0", "clar.A"],
        {"clar.Q0": ("Q0", 2.5), "clar.A": ("A", 0.8)},
        times=(0.0, 0.2),
    ),
    "setpoint_splitter_constants": Case(
        _scheduled_splitter,
        ["split.Q0", "split.A"],
        {"split.Q0": ("Q0", 4.0), "split.A": ("A", 0.2)},
        times=(0.0, 0.4),
    ),
    "threshold_splitter_constants": Case(
        _scheduled_threshold,
        ["split.Q0", "split.A"],
        {"split.Q0": ("Q0", 5.0), "split.A": ("A", 2.0)},
        times=(0.0, 0.5),
    ),
    "primary_clarifier_constants": Case(
        lambda m, f0=0.2, A=0.5: _primary(m, f_PS="f0*(1 + A*t)", constants={"f0": f0, "A": A}),
        ["primary.f_corr", "primary.f_X", "primary.f0", "primary.A"],
        {"primary.f0": ("f0", 0.3), "primary.A": ("A", 0.2)},
        times=(0.0, 0.5),
        state=_mbr_state,
    ),
    "takacs_constants": Case(
        lambda asm1, Q0=18000.0, A=1800.0: _takacs(
            asm1, underflow_Q=SCHEDULE, constants={"Q0": Q0, "A": A}
        ),
        ["settler.v0", "settler.vmax", "settler.rh", "settler.rp", "settler.fns", "settler.Q0",
         "settler.A"],
        {"settler.Q0": ("Q0", 16000.0), "settler.A": ("A", 2500.0)},
        model="asm1",
        times=(0.0, 0.2),
        state=_takacs_state,
    ),
}
CASES.update(CONSTANT_CASES)


@pytest.fixture
def build(request):
    """``build(case, **settings)``: the case's plant at its settings."""

    def make(case, **settings):
        if case.build is None:  # the shared small SBR (conftest.py)
            return request.getfixturevalue("make_small_sbr_plant")(feed="storage", **settings)
        return case.build(request.getfixturevalue(case.model), **settings)

    return make


def _evaluate(plant, y, params, t):
    """The plant's RHS and every stream (flow, concentrations, scalars) at
    ``(t, y)``, as one vector."""
    parts = [plant.derivative(y, params, t=t)]
    for _key, s in sorted(plant.outputs_at(jnp.asarray(t), y, params).items()):
        parts += [jnp.atleast_1d(s.Q), jnp.atleast_1d(s.C)]
        parts += [jnp.atleast_1d(v) for _, v in sorted(s.scalars.items())]
    return jnp.concatenate([jnp.ravel(p) for p in parts])


def _state(case, plant):
    return plant.initial_state() if case.state is None else case.state(plant)


def _operating_names(plant):
    models = {m.name for m in plant._ordered_models()}
    return [n for n in plant.parameter_names() if n.split(".")[0] not in models]


@pytest.mark.parametrize("case_id", list(CASES))
def test_each_setting_is_a_named_parameter_seeded_with_its_value(case_id, build):
    case = CASES[case_id]
    plant = build(case)
    assert _operating_names(plant) == case.names
    defaults = plant.default_parameters()
    for name in case.names:
        unit, setting = name.split(".", 1)
        expected = plant._parameter_owners()[unit]._parameter_setpoints()[setting].default
        assert float(defaults[plant.parameter_index(name)]) == expected


@pytest.mark.parametrize("case_id", list(CASES))
def test_the_parameter_acts_exactly_as_the_setting(case_id, build):
    """The plant at the parameter's second value gives the RHS and streams of
    the plant rebuilt with that setting, to round-off."""
    case = CASES[case_id]
    plant = build(case)
    y = _state(case, plant)
    for name, (setting, value) in case.changes.items():
        rebuilt = build(case, **{setting: value})
        params = plant.parameter_values({name: value})
        for t in case.times:
            got = _evaluate(plant, y, params, t)
            want = _evaluate(rebuilt, y, rebuilt.default_parameters(), t)
            np.testing.assert_allclose(got, want, rtol=1e-12, atol=0, err_msg=f"{name} at t={t}")


@pytest.mark.parametrize("case_id", list(CASES))
def test_the_derivative_by_each_parameter_matches_a_finite_difference(case_id, build):
    """Forward-mode AD of the RHS and streams along one parameter against a
    central difference with a step of 1e-4 of the parameter's value (truncation
    ~1e-8 relative; a smaller step loses the weak dependences, such as the
    settler's on ``fns``, to round-off), and the parameter moves something at
    one of the times; a parameter the case lists as inert moves nothing."""
    case = CASES[case_id]
    plant = build(case)
    y = _state(case, plant)
    p0 = plant.default_parameters()
    for name in case.names:
        i = plant.parameter_index(name)
        e = jnp.zeros_like(p0).at[i].set(1.0)
        if name in case.inert:
            for t in case.times:
                _, ad = jax.jvp(lambda p, _t=t: _evaluate(plant, y, p, _t), (p0,), (e,))
                np.testing.assert_array_equal(ad, 0.0, err_msg=f"{name} at t={t}")
            continue
        h = 1e-4 * (abs(float(p0[i])) or 1.0)
        moved = 0.0
        for t in case.times:

            def f(p, _t=t):
                return _evaluate(plant, y, p, _t)

            _, ad = jax.jvp(f, (p0,), (e,))
            fd = (f(p0 + h * e) - f(p0 - h * e)) / (2 * h)
            scale = float(jnp.max(jnp.abs(f(p0))))
            moved = max(moved, float(jnp.max(jnp.abs(ad))))
            np.testing.assert_allclose(
                ad, fd, rtol=1e-6, atol=1e-8 * scale, err_msg=f"{name} at t={t}"
            )
        assert moved > 0.0, f"{name} moves nothing at {case.times}"


def test_a_setting_out_of_its_mode_is_no_parameter(simple_model, make_small_sbr_plant):
    """A storage tank under level control has no ``output_flow`` parameter, one
    with a fixed release no level-controller ones, and a batch-fed SBR's
    ``feed_flow`` (which only checks its inlet) is none."""
    level = _operating_names(_level_control(simple_model))
    fixed = _operating_names(_fixed_release(simple_model))
    assert "store.output_flow" not in level
    assert fixed == ["store.output_flow"]
    assert _operating_names(make_small_sbr_plant(feed="batch")) == ["sbr.decant_flow", "sbr.T"]


# --- through a steady state, against closed forms -----------------------------

Q, V, K, A_IN, B_IN = 10.0, 100.0, 0.1, 1.0, 2.0


def test_a_unit_without_a_model_reads_its_setpoints_from_the_defaults(simple_model):
    """A controller that senses a signal, not a stream, has no model, and still
    owns its flow setpoints.

    Its parameter slice is its flow block alone, read through the plant's
    parameter layout, so that layout has to be there on a plant nothing has
    solved, coerced or calibrated yet (#1458).
    """
    plant = _sensor_loop(simple_model)
    plant.add_unit(
        PIController(
            name="pi",
            model=None,
            measured_species=None,
            measured_signal="a_meas",
            setpoint=1.0,
            Kp=40.0,
            Ti=0.003,
            Tt=0.002,
            offset=0.3,
            out_min=0.0,
            out_max=10.0,
            signal_name="kla",
        )
    )

    slice_of_pi = plant._params_for_unit("pi", plant.default_parameters())

    # parameter_settings order: setpoint, Kp, Ti, Tt, offset.
    np.testing.assert_allclose(np.asarray(slice_of_pi), [1.0, 40.0, 0.003, 0.002, 0.3])


def test_mbr_steady_solids_follow_the_wasting_flow(simple_model):
    """An MBR on ``A -> B`` (rate ``k A``) rejecting ``B``, fed ``A_in`` and
    ``B_in``. At steady state ``A = Q A_in / (Q + k V)`` and the solids balance
    ``Q B_in + k A V = D B`` with ``D = Q_w + (Q - Q_w)(1 - r)`` give ``B = S / D``
    (``S = Q B_in + k A V``), ``dB/dQ_w = -S r / D**2`` and
    ``dB/dr = S (Q - Q_w) / D**2``."""
    plant = _mbr(simple_model, fouling_rate=0.0, fouling_relax=0.1)
    r, q_w = 0.999, 2.0
    a = Q * A_IN / (Q + K * V)
    d = q_w + (Q - q_w) * (1 - r)
    supply = Q * B_IN + K * a * V
    params = plant.default_parameters()
    state = plant.steady_state(params, tol=1e-12).state

    def b(y):
        return plant.states_by_unit(y)["mbr"][1]

    assert float(b(state)) == pytest.approx(supply / d, rel=1e-8)
    s = plant.steady_state_sensitivity(
        params, state=state, output_fn=b, wrt=["mbr.waste_flow", "mbr.rejection"]
    )
    expected = [[-supply * r / d**2, supply * (Q - q_w) / d**2]]
    np.testing.assert_allclose(np.asarray(s), expected, rtol=1e-7)


def test_the_do_setpoint_moves_the_controlled_concentration_one_for_one(simple_model):
    """With integral action the PI loop holds the sensed ``A`` at its setpoint,
    so ``dA/d(setpoint) = 1`` at the steady state."""
    plant = _do_loop(simple_model, do_setpoint=2.0)
    params = plant.parameter_values({"tank_aeration.setpoint": 2.5})
    state = plant.steady_state(params, tol=1e-12).state

    def a(y):
        return plant.states_by_unit(y)["tank"][0]

    assert float(a(state)) == pytest.approx(2.5, rel=1e-8)
    s = plant.steady_state_sensitivity(
        params, state=state, output_fn=a, wrt=["tank_aeration.setpoint"]
    )
    np.testing.assert_allclose(np.asarray(s), [[1.0]], rtol=1e-7)


def test_a_fixed_dose_flow_sets_the_steady_tank_by_its_closed_form(simple_model):
    """``q`` of reagent ``A = 5`` dosed into the feed: at steady state
    ``A = (Q A_in + 5 q) / (Q + q + k V)``, whose derivative by ``q`` is
    ``(5 (Q + k V) - Q A_in) / (Q + q + k V)**2``."""
    plant = _fixed_dose(simple_model, flow=0.5)
    q, c_r = 0.8, 5.0
    params = plant.parameter_values({"dose.flow": q})
    state = plant.steady_state(params, tol=1e-12).state

    def a(y):
        return plant.states_by_unit(y)["tank"][0]

    assert float(a(state)) == pytest.approx((Q * A_IN + c_r * q) / (Q + q + K * V), rel=1e-8)
    s = plant.steady_state_sensitivity(params, state=state, output_fn=a, wrt=["dose.flow"])
    expected = (c_r * (Q + K * V) - Q * A_IN) / (Q + q + K * V) ** 2
    np.testing.assert_allclose(np.asarray(s), [[expected]], rtol=1e-7)


# --- reports read the parameters the run used ---------------------------------


def test_mbr_tmp_uses_the_membrane_area_parameter(simple_model):
    """``tmp`` at a parameter vector equals ``tmp`` of the unit rebuilt with that
    area: ``tmp_viscosity * (Q / area) * (R_m + R_f)``."""
    plant = _mbr(simple_model)
    unit = plant.units["mbr"]
    plant.check()
    params = plant._params_for_unit("mbr", plant.parameter_values({"mbr.membrane_area": 8.0}))
    got = float(unit.tmp(jnp.asarray(0.3), jnp.asarray(4.0), params))
    assert got == pytest.approx(1.0 * (4.0 / 8.0) * (1.0 + 0.3), rel=1e-12)
    assert float(unit.tmp(jnp.asarray(0.3), jnp.asarray(4.0))) == pytest.approx(
        (4.0 / 5.0) * 1.3, rel=1e-12
    )


def test_the_dose_flow_series_reads_the_dose_parameter(simple_model):
    plant = _fixed_dose(simple_model, flow=0.5)
    sol = plant.solve((0.0, 1.0), t_eval=jnp.asarray([0.0, 1.0]))
    params = plant.parameter_values({"dose.flow": 0.8})
    series = dose_flow_series(plant, "dose", sol.t, sol, params)
    np.testing.assert_array_equal(series, [0.8, 0.8])


def test_digester_gas_reads_the_outflow_coefficient_parameter(plantwide_core):
    """The reported biogas of a run at ``k_p`` equals that of the digester built
    with that ``k_p``, from the same states."""
    plant, rebuilt = _digester(plantwide_core), _digester(plantwide_core, k_p=3.0e4)
    y0 = _digester_state(plant)
    run = plant.solve((0.0, 0.01), y0=y0, t_eval=jnp.asarray([0.0, 0.01]))
    # The run's states read at other parameters: a solution that holds none.
    sol = PlantSolution(t=run.t, state=run.state, plant=plant)
    got = plant.digester_gas(sol, plant.parameter_values({"dig.k_p": 3.0e4}))
    rebuilt.initial_state()  # lays its state out, as a solve does
    states = replace(sol, plant=rebuilt)
    want = rebuilt.digester_gas(states, rebuilt.default_parameters())
    np.testing.assert_allclose(np.asarray(got.Q), np.asarray(want.Q), rtol=1e-12)
    assert float(got.Q[0]) != pytest.approx(float(plant.digester_gas(run).Q[0]), rel=1e-3)


def test_storage_report_reads_the_feed_flow_parameter(make_small_sbr_plant):
    """The holding volume's draw in a fill phase is the ``feed_flow`` parameter
    while the volume is above its band."""
    plant = make_small_sbr_plant(feed="storage")
    run = plant.solve((0.0, 2.0), t_eval=jnp.asarray([0.5, 1.0]))
    # The run's states read at another feed flow: a solution that holds none.
    sol = PlantSolution(t=run.t, state=run.state, plant=plant)
    report = storage_report(plant, sol, "sbr", plant.parameter_values({"sbr.feed_flow": 12.0}))
    np.testing.assert_allclose(report.draw, [12.0, 12.0], rtol=1e-12)


# --- the parameter layout read before a solve is the solve's -------------------


def test_parameter_order_is_the_same_before_and_after_the_first_solve(simple_model):
    """A plant added out of evaluation order (the splitter before the tank that
    feeds it) numbers its parameters as its solve will: the tank's block, then
    the splitter's, whether read before or after the solve."""
    from aquakin.plant.mixer import SetpointSplitter

    plant = Plant("p", time_unit="s")
    plant.add_unit(
        SetpointSplitter(
            name="split", model=simple_model, output_port_flows={"r": 3.0}, remainder_port="out"
        )
    )
    plant.add_unit(_tank(simple_model, Aeration(species="A", kla=0.3, do_sat=4.0)))
    plant.connect("tank.out", "split.in")
    plant.add_influent("feed", constant_feed(simple_model), to="tank.inlet")
    before = (plant.parameter_names(), np.asarray(plant.default_parameters()))
    plant.solve((0.0, 1.0))
    assert before[0] == plant.parameter_names()
    assert before[0] == [
        "simple_decay.A_to_B.k",
        "tank.kla",
        "tank.alpha",
        "tank.beta",
        "tank.do_sat",
        "tank.T",
        "split.r",
    ]
    np.testing.assert_array_equal(before[1], plant.default_parameters())


def test_a_derived_controllers_setpoint_is_a_parameter_before_any_solve(simple_model):
    """The DO controller an ``Aeration(do_setpoint=...)`` implies is derived when
    the parameters are first read, so its setpoint can be set before solving."""
    plant = _do_loop(simple_model, do_setpoint=2.0)
    params = plant.parameter_values({"tank_aeration.setpoint": 2.5})
    assert float(params[plant.parameter_index("tank_aeration.setpoint")]) == 2.5
    assert plant.parameter_names()[-5:] == [
        "tank_aeration.setpoint",
        "tank_aeration.Kp",
        "tank_aeration.Ti",
        "tank_aeration.Tt",
        "tank_aeration.offset",
    ]


def test_dynamic_sensitivity_to_a_fraction_in_a_recycle_loop_matches_a_finite_difference(
    simple_model,
):
    """``Plant.solve_sensitivity`` along a primary clarifier's sludge fraction
    ``f_PS``, whose underflow is recycled to the first of two tanks, against a
    central difference of two solves (step 1e-5; both solves at ``rtol=1e-10``,
    so the difference is good to about 1e-5 relative)."""
    from aquakin.plant import PrimaryClarifier

    plant = Plant("loop", time_unit="s")
    plant.add_unit(
        CSTRUnit(
            name="tank",
            model=simple_model,
            volume=100.0,
            input_port_names=["inlet", "rec"],
            conditions=T_REF,
        )
    )
    plant.add_unit(
        CSTRUnit(
            name="tank2",
            model=simple_model,
            volume=50.0,
            input_port_names=["in"],
            conditions=T_REF,
        )
    )
    plant.add_unit(
        PrimaryClarifier(
            name="primary", model=simple_model, volume=20.0, f_PS=0.3, settling_species=("B",)
        )
    )
    plant.connect("tank.out", "tank2.in")
    plant.connect("tank2.out", "primary.inlet")
    plant.connect("primary.underflow", "tank.rec")
    plant.add_influent("feed", constant_feed(simple_model), to="tank.inlet")
    p0 = plant.default_parameters()
    y0 = plant.initial_state().at[0].set(0.2)
    t_eval = jnp.linspace(0.0, 20.0, 5)
    i, h = plant.parameter_index("primary.f_PS"), 1e-5

    def a2(p):
        sol = plant.solve((0.0, 20.0), params=p, y0=y0, t_eval=t_eval, rtol=1e-10, atol=1e-12)
        return np.asarray(sol.C_named("tank2", "A"))

    fd = (a2(p0.at[i].add(h)) - a2(p0.at[i].add(-h))) / (2 * h)
    _, _, S = plant.solve_sensitivity(
        p0,
        wrt=["primary.f_PS"],
        t_span=(0.0, 20.0),
        t_eval=t_eval,
        y0=y0,
        settings=PlantSensitivitySettings(rtol=1e-10),
    )[:3]
    got = np.asarray(S[:, plant.states_by_unit(jnp.arange(y0.shape[0]))["tank2"][0], 0])
    assert np.max(np.abs(fd)) > 0.05
    np.testing.assert_allclose(got, fd, rtol=1e-5, atol=1e-8)


def test_aeration_factors_set_the_steady_tank_by_their_closed_form(simple_model):
    """The tank of ``_aerated`` at steady state: with ``d = Q/V``, the process kLa
    ``a = alpha kLa`` and saturation ``s = beta do_sat``,
    ``A = (d A_in + a s) / (d + k + a)``. Its derivatives are
    ``dA/dalpha = kLa (s (d + k) - d A_in) / (d + k + a)**2`` and
    ``dA/dbeta = a do_sat / (d + k + a)``, ``dA/ddo_sat = a beta / (d + k + a)``."""
    plant = _aerated(simple_model)
    kla, alpha, beta, do_sat = 0.3, 0.8, 0.95, 4.0
    d, a, s = Q / V, alpha * kla, beta * do_sat
    D = d + K + a
    params = plant.default_parameters()
    state = plant.steady_state(params, tol=1e-12).state

    def tank_a(y):
        return plant.states_by_unit(y)["tank"][0]

    assert float(tank_a(state)) == pytest.approx((d * A_IN + a * s) / D, rel=1e-8)
    sens = plant.steady_state_sensitivity(
        params, state=state, output_fn=tank_a, wrt=["tank.alpha", "tank.beta", "tank.do_sat"]
    )
    expected = [[kla * (s * (d + K) - d * A_IN) / D**2, a * do_sat / D, a * beta / D]]
    np.testing.assert_allclose(np.asarray(sens), expected, rtol=1e-7)


def test_aerated_sbr_phases_must_have_distinct_names(sbr_model):
    """Each aerated phase's kLa is named after the phase, so two aerated phases
    sharing a name are refused."""
    with pytest.raises(ValueError, match=r"aerated phases \['react'\] share a name"):
        SBRUnit(
            "sbr",
            sbr_model,
            [SBRPhase("react", 5.0, kla=1.0), SBRPhase("react", 5.0, kla=2.0)],
            full_volume=100.0,
            feed_flow=None,
            decant_flow=10.0,
            settling=InterfaceSettling(v_settle=2.0, area=10.0, remix_rate=1.0),
            feed="continuous",
            oxygen_species="A",
            conditions=T_REF,
        )


def test_an_influent_temperature_offset_acts_as_the_reactor_temperature_it_sets(asm1):
    """A tank fed at a carried temperature runs its kinetics at it, so the
    steady state's sensitivity to the influent's ``T_offset`` equals that to
    ``tank.T`` of the same tank fed no temperature, at the same temperature.
    Both are IFT sensitivities of steady states solved to 1e-12."""
    carried = _asm1_tank(asm1, influent_T=288.15)
    static = _asm1_tank(asm1, influent_T=None, T=288.15)

    def sensitivity(plant, name):
        params = plant.default_parameters()
        state = plant.steady_state(params, tol=1e-12).state
        return np.asarray(
            plant.steady_state_sensitivity(params, state=state, output_fn=lambda y: y, wrt=[name])
        )

    by_offset = sensitivity(carried, "feed.T_offset")
    by_reactor = sensitivity(static, "tank.T")
    assert np.max(np.abs(by_reactor)) > 0.0
    np.testing.assert_allclose(
        by_offset, by_reactor, rtol=1e-8, atol=1e-12 * np.max(np.abs(by_reactor))
    )


def _sized_activated_sludge(asm1, volume=1000.0, area=300.0):
    """An aerated ASM1 tank into a Takács settler, both sized, the underflow
    wasted: the reactor volume and the blanket both count in the SRT."""
    from aquakin.plant.takacs import _BSM1_TAKACS_DEFAULTS

    plant = Plant("p", time_unit="d")
    plant.add_unit(
        CSTRUnit(
            name="tank",
            model=asm1,
            volume=volume,
            input_port_names=["inlet"],
            conditions={"T": 293.15},
            aeration=Aeration(kla=240.0),
            size_parameters=True,
        )
    )
    plant.add_unit(
        TakacsClarifier(
            name="settler",
            model=asm1,
            area=area,
            height=4.0,
            underflow_Q=500.0,
            settling_params=dict(_BSM1_TAKACS_DEFAULTS),
            size_parameters=True,
        )
    )
    plant.connect("tank.out", "settler.inlet")
    feed = InfluentSeries.constant(asm1, SS=60.0, SNH=30.0, XS=200.0, XB_H=50.0, Q=5000.0)
    plant.add_influent("feed", feed, to="tank.inlet")
    return plant


def _two_point_solution(plant):
    """The tank at mixed-liquor solids with a thickening blanket at t = 0, and
    the same state 20% higher at t = 1, so accumulation is not zero."""
    from aquakin.plant.results import PlantSolution

    m = plant.units["tank"].model
    tank = m.concentrations({"SS": 5.0, "SNH": 3.0, "XS": 100.0, "XB_H": 2000.0, "SO": 2.0})
    blanket = jnp.linspace(3000.0, 10.0, plant.units["settler"].state_size)
    y0 = plant.initial_state(overrides={"tank": tank, "settler": blanket})
    return PlantSolution(t=jnp.asarray([0.0, 1.0]), state=jnp.stack([y0, 1.2 * y0]), plant=plant)


def test_the_mass_balance_and_the_sludge_age_read_sized_units_parameters(asm1):
    """The mass balance (each unit's inventory, the reaction integral) and the
    sludge age (the reactor volume, the settler blanket) of a plant whose tank
    volume and settler area are parameters, read at other values, are those of
    the plant rebuilt at those sizes over the same trajectory."""
    from aquakin.plant.design import sludge_metrics
    from aquakin.plant.sized import unit_volume

    plant = _sized_activated_sludge(asm1)
    rebuilt = _sized_activated_sludge(asm1, volume=800.0, area=250.0)
    params = plant.parameter_values({"tank.volume": 800.0, "settler.area": 250.0})
    sol, sol_rebuilt = _two_point_solution(plant), _two_point_solution(rebuilt)

    assert float(unit_volume(plant, "tank", params)) == 800.0
    assert float(unit_volume(plant, "settler", params)) == 250.0 * 4.0
    assert float(unit_volume(plant, "settler")) == 300.0 * 4.0

    got, want = plant.mass_balance(sol, params=params), rebuilt.mass_balance(sol_rebuilt, params=rebuilt.default_parameters())
    default = plant.mass_balance(sol, params=plant.default_parameters())
    for q in ("COD", "N"):
        assert got[q].accumulation == pytest.approx(want[q].accumulation, rel=1e-12, abs=0)
        assert got[q].gas == pytest.approx(want[q].gas, rel=1e-12, abs=0)
        assert got[q].accumulation != pytest.approx(default[q].accumulation, rel=1e-3)

    ports = {
        "reactor_units": ["tank"],
        "effluent_port": "settler.overflow",
        "waste_port": "settler.underflow",
    }
    got = sludge_metrics(plant, sol, params, **ports)
    want = sludge_metrics(rebuilt, sol_rebuilt, rebuilt.default_parameters(), **ports)
    assert got.reactor_volume == want.reactor_volume == 800.0
    assert got.solids_inventory == pytest.approx(want.solids_inventory, rel=1e-12, abs=0)
    assert pytest.approx(want.SRT, rel=1e-12, abs=0) == got.SRT
    at_defaults = sludge_metrics(plant, sol, plant.default_parameters(), **ports)
    assert pytest.approx(at_defaults.SRT, rel=1e-3) != got.SRT


def test_unit_volume_refuses_a_unit_without_a_fixed_volume(simple_model):
    from aquakin.plant.sized import unit_volume

    plant = _ratio(simple_model)
    with pytest.raises(TypeError, match="split"):
        unit_volume(plant, "split")


@pytest.mark.parametrize("case_id", [k for k, c in SIZE_CASES.items() if "volume" in str(c.changes)])
def test_the_volume_readers_return_the_volume_parameter(case_id, build):
    """``unit_volume`` (the plant-level reader) and, for a unit that declares
    one, its ``"liquid"`` compartment volume read the volume parameter, not the
    built volume."""
    from aquakin.plant.sized import unit_volume

    case = CASES[case_id]
    name, (_, value) = next((n, c) for n, c in case.changes.items() if n.endswith(".volume"))
    unit_name = name.split(".")[0]
    plant = build(case)
    params = plant.parameter_values({name: value})
    assert float(unit_volume(plant, unit_name, params)) == value
    unit = plant.units[unit_name]
    if "liquid" in unit.state_layout().compartments and not isinstance(unit, StorageTank):
        y = plant.states_by_unit(_state(case, plant))[unit_name]
        volumes = unit.compartment_volumes(y, plant._params_for_unit(unit_name, params))
        assert float(volumes["liquid"]) == value


def test_a_stateful_unit_without_a_volume_holds_nothing_in_the_balance(simple_model):
    """A unit whose state is a concentration vector but whose layout puts it
    in no compartment (no volume) contributes no inventory, rather than one at
    a volume it does not have; the tank beside it holds its volume times its
    content."""
    from aquakin.plant import MixerUnit
    from aquakin.plant.balance import _unit_inventory
    from aquakin.plant.state_layout import StateLayout, scalar

    class HoldsConcentrations(MixerUnit):
        @property
        def state_size(self):
            return self.model.n_species

        def state_layout(self):
            # Its concentrations are declared in no compartment.
            return StateLayout(tuple(scalar(sp) for sp in self.model.species))

    held = HoldsConcentrations("held", input_port_names=["a"], model=simple_model)
    plant = _plant(simple_model, _tank(simple_model), "tank.inlet", held)
    params = plant._coerce_params(plant.default_parameters())
    content = {simple_model.name: {"COD": np.ones(simple_model.n_species)}}
    state = jnp.ones(simple_model.n_species)
    assert _unit_inventory(plant, "held", state, content, params) == {}
    tank = _unit_inventory(plant, "tank", state, content, params)
    assert tank["COD"] == 100.0 * simple_model.n_species


@pytest.mark.parametrize("value", [1.3, -0.1])
def test_a_ratio_splitter_fraction_outside_zero_one_is_refused(simple_model, value):
    """``parameter_values`` refuses a fraction the splitter cannot run at: past
    1 the last port took a negative flow and the solve went on."""
    plant = _ratio(simple_model)
    with pytest.raises(ValueError, match=r"'split' fractions must be in \[0, 1\]"):
        plant.parameter_values({"split.a": value})


def test_ratio_splitter_fractions_summing_past_one_are_refused(simple_model):
    """Each fraction in range but together past 1 leaves the last port negative."""
    unit = RatioSplitter(
        name="split", model=simple_model, output_port_ratios={"a": 0.2, "b": 0.3, "c": 0.5}
    )
    plant = _plant(simple_model, unit, "split.in")
    assert float(plant.parameter_values({"split.a": 0.6})[plant.parameter_index("split.a")]) == 0.6
    with pytest.raises(ValueError, match=r"sum to 1\.1, past 1"):
        plant.parameter_values({"split.a": 0.6, "split.b": 0.5})


@pytest.mark.parametrize(
    ("a", "expected"), [(1.3, (1000.0, 0.0)), (-0.2, (0.0, 1000.0)), (0.7, (700.0, 300.0))]
)
def test_a_ratio_splitter_bounds_an_unchecked_fraction(simple_model, a, expected):
    """A parameter vector set directly (an optimizer step) is not checked, so
    the fractions are bounded: no port carries a negative flow or more than
    the inlet, and a fraction inside [0, 1] is used as it is."""
    plant = _ratio(simple_model)
    params = plant._coerce_params(plant.default_parameters())
    params = params.at[plant.parameter_index("split.a")].set(a)
    unit = plant.units["split"]
    flows = unit.flow_outputs({"in": jnp.asarray(1000.0)}, plant._params_for_unit("split", params))
    assert (float(flows["a"]), float(flows["b"])) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    ("ratios", "step"),
    [({"a": 0.0, "b": 1.0}, 1e-6), ({"a": 1.0, "b": 0.0}, -1e-6),
     ({"a": 1.0, "b": 0.0, "c": 0.0}, -1e-6), ({"a": 0.3, "b": 0.7}, 1e-6)],
)
def test_a_ratio_splitter_fraction_on_a_bound_has_the_whole_gradient(simple_model, ratios, step):
    """A fraction exactly on a bound (0, or the free fractions summing to 1: a
    closed bypass, everything to one port) has the derivative of the fraction
    inside the bounds, the one-sided finite difference taken into them, which
    conserves flow: the outlet flows' derivatives sum to 0. The bounds' ties
    once gave each side half the gradient (#1637)."""
    unit = RatioSplitter(name="split", model=simple_model, output_port_ratios=ratios)
    plant = _plant(simple_model, unit, "split.in")
    params = plant._coerce_params(plant.default_parameters())
    i = plant.parameter_index("split.a")

    def flows(p):
        out = unit.flow_outputs({"in": jnp.asarray(1000.0)}, plant._params_for_unit("split", p))
        return jnp.stack([out[port] for port in ratios])

    derivative = np.asarray(jax.jacfwd(flows)(params)[:, i])
    one_sided = (np.asarray(flows(params.at[i].add(step))) - np.asarray(flows(params))) / step
    np.testing.assert_allclose(derivative, one_sided, rtol=1e-6, atol=1e-6)
    assert abs(derivative[0]) == pytest.approx(1000.0, rel=1e-12)
    assert derivative.sum() == pytest.approx(0.0, abs=1e-9)
    np.testing.assert_allclose(np.asarray(jax.jacrev(flows)(params)[:, i]), derivative, rtol=1e-12)
