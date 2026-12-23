"""Validation: BSM1's default closed loop reproduces the published steady state.

``build_bsm1_closed_loop`` runs BSM1 with its two default PI loops: oxygen in
tank 5 on kLa5 and nitrate in tank 2 on the internal recycle, the recycle pump
following the controller's signal (``SetpointSplitter.flow_signals``). Under the
constant influent, the BSM1 kinetic parameters (15 °C) and ideal sensors, its
steady state is the one the BSM1 report tabulates for the closed loop (Alex et
al. 2008, Appendix 5): the five reactors' states, the effluent, and the internal
recycle flow the nitrate loop settles at. The benchmark settler's own flux rule
(``settler_interface_flux="takacs"``) is used, as the reference does.

The published values carry five or six significant figures, and the steady
state is solved to a scaled residual of 1e-6, so states are compared to a
relative 1e-4 (a state under 1e-2, the oxygen of the anoxic tanks, to an
absolute 1e-5 g/m³).

References
----------
Alex, J. et al. (2008). Benchmark Simulation Model no. 1 (BSM1). IWA Task
Group on Benchmarking of Control Strategies for WWTPs, Lund University report
LTH-IEA-7229.
"""

import pytest

import aquakin
from aquakin.plant.bsm import build_bsm1_closed_loop
from aquakin.plant.bsm.bsm1 import BSM1_Q_AVG
from aquakin.plant.bsm.bsm2 import BSM2_ASM1_PARAMETERS
from aquakin.plant.metrics import derived_TSS

pytestmark = pytest.mark.validation

#: The BSM1 constant (stabilization) influent, report Table 5.
_FEED = {
    "SI": 30.0,
    "SS": 69.5,
    "XI": 51.2,
    "XS": 202.32,
    "XB_H": 28.17,
    "SNH": 31.56,
    "SND": 6.95,
    "XND": 10.59,
    "SALK": 7.0,
}

#: The closed-loop steady state, report Appendix 5 (g/m³; SALK mol/m³).
_REACTORS = {
    "tank1": dict(
        SI=30.0,
        SS=3.2439,
        XI=1149.1683,
        XS=98.6029,
        XB_H=2552.1095,
        XB_A=151.6721,
        XP=446.9249,
        SO=0.0076964,
        SNO=3.5133,
        SNH=11.8312,
        SND=1.3621,
        XND=6.1775,
        SALK=5.3399,
    ),
    "tank2": dict(
        SI=30.0,
        SS=1.6707,
        XI=1149.1683,
        XS=91.7032,
        XB_H=2552.3711,
        XB_A=151.5303,
        XP=448.0839,
        SO=6.0271e-05,
        SNO=1.0,
        SNH=12.5482,
        SND=0.78899,
        XND=5.9537,
        SALK=5.5706,
    ),
    "tank3": dict(
        SI=30.0,
        SS=1.2195,
        XI=1149.1683,
        XS=69.6594,
        XB_H=2560.2025,
        XB_A=152.6873,
        XP=449.6336,
        SO=1.635,
        SNO=6.2289,
        SNH=7.3197,
        SND=0.8307,
        XND=4.7131,
        SALK=4.8236,
    ),
    "tank4": dict(
        SI=30.0,
        SS=0.97326,
        XI=1149.1683,
        XS=54.4484,
        XB_H=2563.3104,
        XB_A=153.7108,
        XP=451.1853,
        SO=2.4745,
        SNO=11.0693,
        SNH=2.7825,
        SND=0.75276,
        XND=3.8403,
        SALK=4.1538,
    ),
    "tank5": dict(
        SI=30.0,
        SS=0.80801,
        XI=1149.1683,
        XS=44.4828,
        XB_H=2562.8514,
        XB_A=154.163,
        XP=452.7367,
        SO=2.0,
        SNO=13.5243,
        SNH=0.67193,
        SND=0.6645,
        XND=3.2605,
        SALK=3.8277,
    ),
}
#: The effluent, report Appendix 5 (g/m³): its dissolved species are tank 5's.
_EFFLUENT = dict(SNO=13.5243, SNH=0.67193, XB_H=9.7905)
_EFFLUENT_TSS = 12.5016  # g SS/m³
_INTERNAL_RECYCLE = 16485.6074  # m³/d
_EFFLUENT_FLOW = 18061.0  # m³/d: the influent less the 385 m³/d wastage


def _close(value, published):
    if abs(published) < 1e-2:
        return value == pytest.approx(published, rel=0, abs=1e-5)
    return value == pytest.approx(published, rel=1e-4)


@pytest.fixture(scope="module", params=["ideal", "benchmark"])
def closed_loop(request):
    """The closed loop at its steady state: ``(plant, params, state)``, with ideal
    instruments and with the benchmark's (sensors and the kLa₅ actuator), whose
    readings settle on what they measure, so the steady state is the same."""
    asm1 = aquakin.load_model("asm1")
    plant = build_bsm1_closed_loop(asm1, settler_interface_flux="takacs", sensors=request.param)
    plant.add_influent("feed", asm1.influent(_FEED, Q=BSM1_Q_AVG), to=plant.influent_endpoint)
    # BSM1's kinetic parameters (its asm1init.m), the same 15 °C set as BSM2's,
    # applied at the model's reference temperature so no correction acts on them.
    params = plant.parameter_values()
    for name, value in BSM2_ASM1_PARAMETERS.items():
        params = params.at[plant.parameter_index(f"asm1.{name}")].set(value)
    ss = plant.steady_state(params)
    assert bool(ss.converged)
    return plant, params, ss.state


def test_the_reactors_reach_the_published_closed_loop_steady_state(closed_loop):
    plant, _, state = closed_loop
    index = plant.units["tank1"].model.species_index
    states = plant.states_by_unit(state)
    assert set(_REACTORS["tank1"]) == set(index)  # every state is compared
    misses = [
        (tank, s, float(states[tank][index[s]]), v)
        for tank, published in _REACTORS.items()
        for s, v in published.items()
        if not _close(float(states[tank][index[s]]), v)
    ]
    assert misses == []


def test_the_loops_hold_their_setpoints_at_the_published_recycle_flow(closed_loop):
    plant, params, state = closed_loop
    index = plant.units["tank1"].model.species_index
    states = plant.states_by_unit(state)
    assert float(states["tank2"][index["SNO"]]) == pytest.approx(1.0, rel=1e-6)
    assert float(states["tank5"][index["SO"]]) == pytest.approx(2.0, rel=1e-6)
    signals = plant.signals_at(0.0, state, params)
    assert float(signals["bsm1_Qa"]) == pytest.approx(_INTERNAL_RECYCLE, rel=1e-5)
    streams = plant.outputs_at(0.0, state, params)
    assert float(streams[("tank5_split", "internal_recycle")].Q) == pytest.approx(
        _INTERNAL_RECYCLE, rel=1e-5
    )


@pytest.mark.validates("asm1", source="Alex et al. 2008, BSM1 closed-loop steady state", against="reference_simulation", parameters="published")
def test_the_effluent_is_the_published_one(closed_loop):
    plant, params, state = closed_loop
    index = plant.units["tank1"].model.species_index
    endpoint = tuple(plant.effluent_endpoint.split("."))
    effluent = plant.outputs_at(0.0, state, params)[endpoint]
    assert float(effluent.Q) == pytest.approx(_EFFLUENT_FLOW, rel=1e-6)
    C = effluent.C
    misses = [
        (s, float(C[index[s]]), v)
        for s, v in _EFFLUENT.items()
        if not _close(float(C[index[s]]), v)
    ]
    assert misses == []
    model = plant.units["tank1"].model
    assert float(derived_TSS(C, model)) == pytest.approx(_EFFLUENT_TSS, rel=1e-4)
