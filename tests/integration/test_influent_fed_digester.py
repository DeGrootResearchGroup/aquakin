"""A digester fed by an influent is evaluated as one fed through a mixer is."""

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import CSTRUnit, InfluentSeries, MixerUnit, Plant, evaluate_plant
from aquakin.plant.biogas import digester_feed_flow
from aquakin.plant.digester import ADM1DigesterUnit
from aquakin.plant.performance import EvaluationSettings
from tests.validation.bsm2_digester_reference import INFLUENT, Q_FEED, T_OP, V_LIQ


def solved(adm1, asm1, *, mixer, T=None, time_unit="d"):
    """A day of a digester, its feed varying in flow and, given ``T``, in temperature."""
    plant = Plant("sludge", time_unit=time_unit)
    plant.add_unit(ADM1DigesterUnit("digester", adm1, V_LIQ, conditions={"T": T_OP}))
    t = jnp.array([0.0, 0.5, 1.0])
    C = jnp.tile(adm1.concentrations(INFLUENT, base="zero"), (3, 1))
    feed = InfluentSeries(t=t, Q=Q_FEED * jnp.array([1.0, 1.5, 0.8]), C=C, model=adm1,
                          T=None if T is None else jnp.asarray(T))
    if mixer:
        plant.add_unit(MixerUnit("mix", ["in"], adm1))
        plant.connect("mix.out", "digester")
    plant.add_influent("sludge", feed, to="mix.in" if mixer else "digester")
    # An activated-sludge tank, which the energy (and so the digester) is reported beside.
    plant.add_unit(CSTRUnit("tank", asm1, volume=100.0, input_port_names=["in"],
                            conditions={"T": 293.15}))
    plant.add_influent("sewage", asm1.influent({"SS": 60.0, "SNH": 20.0}, Q=100.0), to="tank.in")
    end = 1.0 if time_unit == "d" else 24.0
    return plant, plant.solve(t_span=(0.0, end), t_eval=jnp.linspace(0.0, end, 9))


def test_it_gives_the_figures_of_the_same_digester_behind_a_mixer(adm1, asm1):
    T = [285.15, 290.15, 283.15]
    direct = evaluate_plant(*solved(adm1, asm1, mixer=False, T=T))
    mixed = evaluate_plant(*solved(adm1, asm1, mixer=True, T=T))
    assert direct.digester["methane"] > 100.0 and direct.digester["heating"] > 1000.0
    assert direct.digester == pytest.approx(mixed.digester, rel=1e-8)
    assert direct.energy["mixing"] == pytest.approx(mixed.energy["mixing"], rel=1e-12)
    assert direct.notes == mixed.notes


def test_its_heating_is_worked_out_at_the_influents_own_temperature(adm1, asm1):
    plant, sol = solved(adm1, asm1, mixer=False, T=[285.15, 290.15, 283.15])
    t = np.asarray(sol.t)
    Q = Q_FEED * np.interp(t, [0.0, 0.5, 1.0], [1.0, 1.5, 0.8])
    T = np.interp(t, [0.0, 0.5, 1.0], [285.15, 290.15, 283.15])
    by_hand = np.trapezoid((T_OP - T) * Q * 1000.0 * 4.186 / 3600.0, t)
    assert evaluate_plant(plant, sol).digester["heating"] == pytest.approx(by_hand, rel=1e-12)


@pytest.mark.parametrize("mixer", [False, True])
def test_a_feed_without_a_temperature_is_taken_at_the_setting_and_said_so(adm1, asm1, mixer):
    plant, sol = solved(adm1, asm1, mixer=mixer)
    ev = evaluate_plant(plant, sol, settings=EvaluationSettings(digester_feed_T_C=12.0))
    t = np.asarray(sol.t)
    Q = Q_FEED * np.interp(t, [0.0, 0.5, 1.0], [1.0, 1.5, 0.8])
    by_hand = np.trapezoid((T_OP - 273.15 - 12.0) * Q * 1000.0 * 4.186 / 3600.0, t)
    assert ev.digester["heating"] == pytest.approx(by_hand, rel=1e-12)
    assert (
        "digester heating: no stream temperature for the feed of 'digester'; "
        "taken as 12 °C (digester_feed_T_C)"
    ) in ev.notes


def test_a_digester_with_two_feeds_is_still_refused(adm1):
    plant = Plant("sludge", time_unit="d")
    plant.add_unit(ADM1DigesterUnit("digester", adm1, V_LIQ, input_port_names=["a", "b"],
                                    conditions={"T": T_OP}))
    for port in ("a", "b"):
        plant.add_influent(port, InfluentSeries.constant(adm1, Q=Q_FEED / 2, **INFLUENT),
                           to=f"digester.{port}")
    sol = plant.solve(t_span=(0.0, 0.1), t_eval=jnp.array([0.0, 0.1]))
    with pytest.raises(ValueError, match="must be fed by one unit's outlet"):
        digester_feed_flow(plant, sol, plant.default_parameters())
