"""An SBR's aeration counts in the plant's aeration and mixing energy and its N₂O.

The SBR is an ``AerationUnit`` whose kLa follows its phases and whose volume is
its state, so ``Plant.evaluate`` and ``direct_n2o_emission`` read its kLa and
volume at every saved time (#1423, step 15). Each figure is checked against a
hand integration over the saved times of the phase schedule written out here,
independent of the unit. A fixed-volume plant keeps its numbers: BSM1's are
checked against the benchmark's closed form and against the value it gave
before the change.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import InterfaceSettling, Plant, SBRAeration, SBRPhase, SBRUnit
from aquakin.plant.bsm import direct_n2o_emission
from aquakin.plant.influent import InfluentExpression

_KLA = 240.0
_PERIOD = 0.65  # fill 0.1, react 0.3 (aerated), settle 0.1, decant 0.1, idle 0.05
#: The saved times, between the phase boundaries so each sits in one phase.
_T = np.arange(0.005, 1.3, 0.01)


def _phases():
    return [
        SBRPhase("fill", 0.10, feed=True),
        SBRPhase("react", 0.30, kla=_KLA),
        SBRPhase("settle", 0.10, settle=True),
        SBRPhase("decant", 0.10, decant=True),
        SBRPhase("idle", 0.05),
    ]


def _tau(t):
    return np.mod(t, _PERIOD)


def _react(t):
    """1 in the aerated react phase, from 0.1 to 0.4 of each cycle."""
    return ((_tau(t) >= 0.1) & (_tau(t) < 0.4)).astype(float)


def _fill(t):
    """1 in the fill phase, the only one stirred without aeration."""
    return (_tau(t) < 0.1).astype(float)


def _mean(y, t):
    return float(np.trapezoid(y, t) / (t[-1] - t[0]))


def _plant(model, composition, **sbr):
    p = Plant("sbr_plant", time_unit="d")
    p.add_unit(SBRUnit(
        "sbr", model, _phases(), full_volume=1000.0, feed_flow=5000.0,
        decant_flow=5000.0, settling=InterfaceSettling(v_settle=400.0, area=200.0),
        initial_fraction=0.5, feed="batch", **sbr))
    p.add_influent("feed", InfluentExpression(
        model, Q="5000*(1 - step(mod(t, 0.65) - 0.1))", composition=composition),
        to="sbr.feed")
    return p


@pytest.fixture(scope="module")
def asm1_sbr(asm1):
    p = _plant(asm1, dict(SS=200.0, SNH=40.0, XS=150.0, XB_H=50.0),
               conditions={"T": 293.15})
    return p, p.solve(t_span=(0.0, 1.3), t_eval=jnp.asarray(_T))


def test_the_sbr_aeration_energy_is_its_phase_kla_integrated_over_its_volume(asm1_sbr):
    """AE = S_sat/1800 * mean_t(kLa(t) V(t)), with kLa the react phase's 240 and
    V the tank's volume state: the benchmark correlation on the SBR."""
    plant, sol = asm1_sbr
    V = np.asarray(sol.unit_state("sbr"))[:, plant.units["sbr"].model.n_species]
    expected = 8.0 / 1800.0 * _mean(_KLA * _react(_T) * V, _T)
    energy = plant.evaluate(sol).energy
    assert energy["aeration"] == pytest.approx(expected, rel=1e-12)
    assert energy["aerated_tanks"] == ["sbr"]


def test_the_sbr_is_mixed_only_where_it_is_stirred_and_unaerated(asm1_sbr):
    """ME = 24 * 0.005 * mean_t(V(t) [fill]): the fill phase is stirred without
    aeration; react is mixed by its aeration, and settle, decant and idle are
    left quiescent."""
    plant, sol = asm1_sbr
    V = np.asarray(sol.unit_state("sbr"))[:, plant.units["sbr"].model.n_species]
    expected = 24.0 * 0.005 * _mean(V * _fill(_T), _T)
    assert plant.evaluate(sol).energy["mixing"] == pytest.approx(expected, rel=1e-12)


def test_an_sbr_kla_needs_the_time(asm1_sbr):
    """The SBR's kLa follows its phases, so reading it without a time is refused;
    with one it is the phase's: 240 in react, 0 in fill."""
    sbr = asm1_sbr[0].units["sbr"]
    with pytest.raises(ValueError, match="aerates by phase, so its kLa depends on the time"):
        sbr.oxygen_kla()
    assert float(sbr.oxygen_kla(t=0.2)) == _KLA
    assert float(sbr.oxygen_kla(t=0.05)) == 0.0


@pytest.fixture(scope="module")
def n2o_sbr(asm3_2step_n2o):
    feed = dict(SS=200.0, SNH4=40.0, XS=150.0, XH=1500.0, XAOB=150.0, XNOB=80.0)
    out = {}
    for strip in (False, True):
        aeration = SBRAeration(stripped={"SN2O": 1.0}) if strip else None
        p = _plant(asm3_2step_n2o, feed, oxygen_species="SO2", aeration=aeration,
                   conditions={"T": 293.15, "pH": 7.5})
        out[strip] = p, p.solve(t_span=(0.0, 1.3), t_eval=jnp.asarray(_T))
    return out


@pytest.mark.parametrize("strip", [False, True], ids=["estimated", "stripped_in_solve"])
def test_the_sbr_n2o_stripping_is_its_phase_kla_times_its_n2o_and_volume(n2o_sbr, strip):
    """The direct N2O emission (kg N/d) is mean_t(kLa(t) SN2O(t) V(t))/1000, the
    react phase's kLa at a transfer ratio of 1 toward a zero saturation: the
    transfer the solve applied when it strips the gas, and the post-solve
    estimate when it does not."""
    plant, sol = n2o_sbr[strip]
    V = np.asarray(sol.unit_state("sbr"))[:, plant.units["sbr"].model.n_species]
    s_n2o = np.asarray(sol.C_named("sbr", "SN2O"))
    expected = _mean(_KLA * _react(_T) * s_n2o * V, _T) * 1e-3
    assert expected > 1e-3  # the react phase holds N2O to strip
    assert direct_n2o_emission(plant, sol) == pytest.approx(expected, rel=1e-10)


#: BSM1's evaluation of the held warm start before the SBR became an
#: AerationUnit, bit for bit.
_BSM1_AERATION = 3341.3866666666668
_BSM1_MIXING = 240.0


def test_bsm1_energy_is_unchanged(held_bsm1):
    """BSM1's aeration energy is S_sat/1800 * sum_i V_i kLa_i (tanks 3 and 4 at
    240, tank 5 at 84, each 1333 m3) and its mixing 24 * 0.005 * 2000 m3 of
    anoxic tanks, exactly as before the change."""
    _plant_, _sol, ev = held_bsm1
    assert ev.aeration_energy == pytest.approx(8.0 / 1800.0 * 1333.0 * (240 + 240 + 84),
                                               rel=1e-12)
    assert ev.mixing_energy == pytest.approx(24.0 * 0.005 * 2000.0, rel=1e-12)
    assert ev.aeration_energy == _BSM1_AERATION
    assert ev.mixing_energy == _BSM1_MIXING


def test_the_sbr_blower_energy_is_its_air_flow_at_its_phase_kla_and_volume(asm1_sbr):
    """With an AerationSystem the energy is 24 * P(Q_air) averaged over time, the
    air flow kLa(t) S_std V(t)/1000 / (SOTE * O2 per m3 of air) and the blower
    power linear in it."""
    from aquakin.plant.aeration_system import AerationSystem, blower_power_kw
    from aquakin.plant.performance import EvaluationSettings

    plant, sol = asm1_sbr
    system = AerationSystem(depth=4.5)
    V = np.asarray(sol.unit_state("sbr"))[:, plant.units["sbr"].model.n_species]
    air = _KLA * _react(_T) * system.standard_do_sat * V / 1000.0 / (
        system.effective_sote() * system.o2_per_air)
    energy = plant.evaluate(sol, settings=EvaluationSettings(aeration_system=system)).energy
    assert energy["air_flow"] == pytest.approx(_mean(air, _T), rel=1e-12)
    assert energy["aeration"] == pytest.approx(
        24.0 * float(blower_power_kw(1.0, system)) * _mean(air, _T), rel=1e-12)


def test_an_sbr_plant_is_told_to_name_its_effluent_and_wastage(asm1_sbr):
    """The SBR is an activated-sludge reactor, so check_spec asks for the
    'effluent' and 'wastage' streams an evaluation reports against; naming the
    effluent leaves only the wastage."""
    from aquakin.plant.performance import missing_roles
    from aquakin.plant.spec import check_spec

    plant = asm1_sbr[0]
    assert missing_roles(plant) == ["effluent", "wastage"]
    warnings = check_spec(plant.to_spec())["warnings"]
    assert [w.split("'")[1] for w in warnings] == ["effluent", "wastage"]
    named = _plant(plant.units["sbr"].model, dict(SS=200.0), conditions={"T": 293.15})
    named.register_stream("effluent", "sbr.effluent")
    assert missing_roles(named) == ["wastage"]


def test_volumes_of_a_plant_with_fixed_and_varying_tanks(asm1):
    """A CSTR's volume is a constant column and the SBR's its volume state at
    each time; the mixed volume weights the SBR's by its phase's mixing (1 in
    fill and react, 0 in settle) and leaves the always-mixed CSTR's; a unit
    with no volume (the influent's mixer) is refused by name."""
    from aquakin.plant import CSTRUnit, MixerUnit
    from aquakin.plant.aeration_history import mixed_volumes, tank_volumes
    from aquakin.plant.results import PlantSolution

    p = _plant(asm1, dict(SS=200.0), conditions={"T": 293.15})
    p.add_unit(CSTRUnit("tank", asm1, 1500.0, ["in"], conditions={"T": 293.15}))
    p.connect("sbr.effluent", "tank.in")
    p.add_unit(MixerUnit("mix", input_port_names=["a"], model=asm1))
    p.connect("tank", "mix.a")
    t = jnp.asarray([0.05, 0.25, 0.45])  # fill, react, settle
    y0 = p.initial_state()
    start, _size = p._state_layout["sbr"]
    V = np.asarray([400.0, 900.0, 1000.0])
    state = jnp.tile(y0, (3, 1)).at[:, start + asm1.n_species].set(V)
    sol = PlantSolution(t=t, state=state, plant=p, params=p.default_parameters())
    # As a solve would, coercing the parameters lays out the plant's vector.
    params = p.default_parameters()
    np.testing.assert_array_equal(np.asarray(tank_volumes(p, sol, params, ["tank", "sbr"])),
                                  np.stack([np.full(3, 1500.0), V], axis=1))
    np.testing.assert_array_equal(np.asarray(mixed_volumes(p, sol, params, ["tank", "sbr"])),
                                  np.stack([np.full(3, 1500.0), V * [1.0, 1.0, 0.0]], axis=1))
    np.testing.assert_array_equal(np.asarray(mixed_volumes(p, sol, params, ["tank"])), [1500.0])
    with pytest.raises(TypeError, match="'mix' has neither a fixed volume nor a liquid"):
        tank_volumes(p, sol, params, ["tank", "mix"])
