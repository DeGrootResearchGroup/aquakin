"""ADM1's acid-base and gas constants follow the temperature condition.

The speciation block solves the pH with equilibrium constants corrected to the
condition ``T``; the rates must use the same temperature dependence. Each test
takes the model's 35 deg C constants (rounded literals in the file) to ``T``
with the van't Hoff ratio of the pH solver's constants or the BSM2 ADM1 Henry
and vapour-pressure forms, computes the expected rate with the pH the model
solved, and compares it with the model's rate at 20, 35 and 55 deg C (#1475).
"""

import math

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.core.ph_solver import equilibrium_constants
from aquakin.plant import InfluentSeries, Plant
from aquakin.plant.biogas import digester_gas
from aquakin.plant.digester import ADM1DigesterUnit
from aquakin.plant.results import PlantSolution
from tests.helpers import FeedTemperatureDigester

R = 8.314462618  # J/mol/K, the gas constant of the pH solver and of arrhenius()
T_REF = 308.15


def _ka(adm1, p, pka_name, system, T):
    """The model's 35 deg C Ka carried to ``T`` by the pH solver's van't Hoff ratio."""
    ratio = float(equilibrium_constants(T)[system] / equilibrium_constants(T_REF)[system])
    return 10.0 ** -float(p[adm1.param_index[pka_name]]) * ratio


def _at(adm1, T):
    """The default state's solved pH and rates at temperature ``T``."""
    C = adm1.concentrations()
    p = adm1.default_parameters()
    cond = dict(adm1.default_conditions().with_(T=T).fields)
    pH = float(adm1.derived_condition_fn(C, p, cond, 0)["pH"])
    rates = dict(zip(adm1.reaction_names, np.asarray(adm1.rates(C, p, cond, 0)), strict=True))
    return C, p, pH, rates


def _value(adm1, vec, name, index):
    return float(vec[index[name]])


@pytest.mark.parametrize(
    ("parameter", "system", "typed_to"), [("pKa_IN", "nh", 1e-6), ("pKa_co2", "co3_1", 1e-4)]
)
def test_the_rates_pKa_is_the_ph_solvers(adm1, parameter, system, typed_to):
    """The file repeats two of the pH solver's constants as parameters, so the
    rates' free ammonia and dissolved CO2 follow the acid-base balance the pH
    was solved with only while the two agree. Each may differ by half a unit of
    the last decimal the file gives it."""
    solver = -math.log10(float(equilibrium_constants(T_REF)[system]))
    value = float(adm1.default_parameters()[adm1.param_index[parameter]])
    assert value == pytest.approx(solver, abs=0.5 * typed_to)


@pytest.mark.parametrize("T", [293.15, 308.15, 328.15])
def test_free_ammonia_inhibition_uses_the_pKa_of_the_solved_pH(adm1, T):
    """Acetate uptake carries the free-ammonia inhibition
    K_I/(K_I + S_IN * Ka/(Ka + [H+])), with the ammonium Ka at T: more free
    ammonia, and so more inhibition, when warmer. Relative to 35 deg C the rate
    moves only by that factor and the pH inhibition, the Hill form
    1/(1 + 10^(n (mid - pH))), n = 3/(pH_UL - pH_LL), at the solved pH."""
    C, p, pH, rates = _at(adm1, T)
    _, _, pH35, rates35 = _at(adm1, 308.15)
    pi, si = adm1.param_index, adm1.species_index
    K_I = _value(adm1, p, "K_I_nh3", pi)
    S_IN = _value(adm1, C, "S_IN", si)
    upper, lower = _value(adm1, p, "pH_UL_ac", pi), _value(adm1, p, "pH_LL_ac", pi)
    n = 3.0 / (upper - lower)

    def inhibition(T_, pH_):
        ka = _ka(adm1, p, "pKa_IN", "nh", T_)
        by_ph = 1.0 / (1.0 + 10.0 ** (n * ((upper + lower) / 2 - pH_)))
        return by_ph * K_I / (K_I + S_IN * ka / (ka + 10.0**-pH_))

    expected = inhibition(T, pH) / inhibition(308.15, pH35)
    assert rates["uptake_acetate"] / rates35["uptake_acetate"] == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("T", [293.15, 308.15, 328.15])
def test_co2_transfer_uses_henry_and_pKa_at_T(adm1, T):
    """CO2 transfer is kLa * (S_IC * [H+]/([H+] + Ka1) - K_H,co2 * R T S_gas_co2),
    with Ka1, K_H,co2 (enthalpy -19410 J/mol) and R T at T."""
    C, p, pH, rates = _at(adm1, T)
    pi, si = adm1.param_index, adm1.species_index
    h = 10.0**-pH
    ka1 = _ka(adm1, p, "pKa_co2", "co3_1", T)
    K_H = _value(adm1, p, "K_H_co2", pi) * math.exp(-19410 / R * (1 / T_REF - 1 / T))
    RT = _value(adm1, p, "R_T", pi) * T / T_REF
    dissolved = _value(adm1, C, "S_IC", si) * h / (h + ka1)
    expected = _value(adm1, p, "kLa", pi) * (
        dissolved - K_H * RT * _value(adm1, C, "S_gas_co2", si)
    )
    assert rates["transfer_co2"] == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("T", [293.15, 308.15, 328.15])
def test_gas_outflow_uses_partial_pressures_at_T(adm1, T):
    """The headspace vents at k_P (P_gas - P_atm) / V_gas, with the partial
    pressures R T S_gas and the water vapour pressure, exp(5290 (1/T_ref - 1/T))
    times its 35 deg C value, at T."""
    C, p, _, rates = _at(adm1, T)
    pi, si = adm1.param_index, adm1.species_index
    RT = _value(adm1, p, "R_T", pi) * T / T_REF
    p_h2o = _value(adm1, p, "p_h2o", pi) * math.exp(5290 * (1 / T_REF - 1 / T))
    s = {n: _value(adm1, C, n, si) for n in ("S_gas_h2", "S_gas_ch4", "S_gas_co2")}
    P_gas = RT * (s["S_gas_h2"] / 16 + s["S_gas_ch4"] / 64 + s["S_gas_co2"]) + p_h2o
    q = _value(adm1, p, "k_P", pi) * max(0.0, P_gas - _value(adm1, p, "P_atm", pi))
    expected = q / _value(adm1, p, "V_gas", pi) * s["S_gas_ch4"]
    assert rates["gas_outflow_ch4"] == pytest.approx(expected, rel=1e-9)


@pytest.fixture(scope="module")
def lone_digester(adm1):
    """One ADM1 digester fed its default liquid, held at its initial state (by
    hand, so it holds no parameter vector: it is read at each one given)."""
    plant = Plant("digester", time_unit="d")
    plant.add_unit(ADM1DigesterUnit(name="digester", model=adm1, volume=3400.0,
                                    conditions={"T": 308.15}))
    plant.add_influent("feed", InfluentSeries.constant(adm1, Q=170.0), to="digester")
    t = jnp.linspace(0.0, 1.0, 3)
    sol = PlantSolution(t=t, state=jnp.tile(plant.initial_state(), (3, 1)), plant=plant)
    return plant, sol


@pytest.mark.parametrize("T", [293.15, 308.15, 328.15])
def test_reported_biogas_is_the_gas_the_model_vents_at_T(adm1, lone_digester, T):
    """``digester_gas`` reports Q = k_P max(0, P_gas - P_atm) P_gas / P_atm with the
    headspace pressure at the digester's temperature (partial pressures R T S_gas
    and the water vapour at T). Where the headspace is above atmospheric, that
    P_gas is also the one the model's own CH4 outflow rate,
    k_P (P_gas - P_atm) / V_gas * S_gas_ch4, implies."""
    plant, sol = lone_digester
    params = plant.default_parameters().at[plant.parameter_index("digester.T")].set(T)
    gas = digester_gas(plant, sol, params=params)
    kinetic = plant._params_for_unit("digester", params)[: adm1.n_params]
    pv = {n: float(kinetic[i]) for n, i in adm1.param_index.items()}
    state = jnp.asarray(sol.unit_state("digester"))[0]
    s = {n: float(state[adm1.species_index[n]]) for n in ("S_gas_h2", "S_gas_ch4", "S_gas_co2")}
    RT = pv["R_T"] * T / T_REF
    P_gas = (RT * (s["S_gas_h2"] / 16 + s["S_gas_ch4"] / 64 + s["S_gas_co2"])
             + pv["p_h2o"] * math.exp(5290 * (1 / T_REF - 1 / T)))
    assert float(gas.p_ch4[0]) == pytest.approx(RT / 64 * s["S_gas_ch4"], rel=1e-12)
    expected_Q = pv["k_P"] * max(0.0, P_gas - pv["P_atm"]) * P_gas / pv["P_atm"]
    assert float(gas.Q[0]) == pytest.approx(expected_Q, rel=1e-9)
    cond = dict(adm1.default_conditions().with_(T=T).fields)
    rate = float(adm1.rates(state, kinetic, cond, 0)[adm1.reaction_names.index("gas_outflow_ch4")])
    if P_gas > pv["P_atm"]:
        implied = rate * pv["V_gas"] / (pv["k_P"] * s["S_gas_ch4"]) + pv["P_atm"]
        assert implied == pytest.approx(P_gas, rel=1e-9)
    else:  # the model stops venting below atmospheric pressure
        assert rate == 0.0


@pytest.fixture(scope="module")
def tank_digester(adm1):
    """ADM1 in a plain tank set to 35 deg C, whose kinetics follow its feed's
    temperature, fed at 55 deg C; held at its initial state."""
    plant = Plant("tank_digester", time_unit="d")
    plant.add_unit(FeedTemperatureDigester("tank", adm1, 3400.0, ["in"], conditions={"T": 308.15}))
    plant.add_influent("feed", InfluentSeries.constant(adm1, Q=170.0, T=328.15), to="tank.in")
    t = jnp.linspace(0.0, 1.0, 3)
    sol = PlantSolution(t=t, state=jnp.tile(plant.initial_state(), (3, 1)), plant=plant,
                        params=plant.default_parameters())
    return plant, sol


def test_reported_biogas_is_at_the_temperature_the_kinetics_ran_at(adm1, tank_digester):
    """A tank whose kinetics run at its 55 deg C feed vents its headspace at
    55 deg C, so ``digester_gas`` reports Q = k_P (P_gas - P_atm) P_gas / P_atm
    with the partial pressures and water vapour at 55 deg C, not at the tank's
    configured 35 (which gave a negative flow)."""
    plant, sol = tank_digester
    T = 328.15
    gas = digester_gas(plant, sol)
    p = adm1.default_parameters()
    pv = {n: float(p[i]) for n, i in adm1.param_index.items()}
    state = jnp.asarray(sol.unit_state("tank"))[0]
    s = {n: float(state[adm1.species_index[n]]) for n in ("S_gas_h2", "S_gas_ch4", "S_gas_co2")}
    RT = pv["R_T"] * T / T_REF
    P_gas = (RT * (s["S_gas_h2"] / 16 + s["S_gas_ch4"] / 64 + s["S_gas_co2"])
             + pv["p_h2o"] * math.exp(5290 * (1 / T_REF - 1 / T)))
    expected_Q = pv["k_P"] * (P_gas - pv["P_atm"]) * P_gas / pv["P_atm"]
    np.testing.assert_allclose(np.asarray(gas.Q), expected_Q, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(gas.p_ch4), RT / 64 * s["S_gas_ch4"], rtol=1e-12)
    assert expected_Q > 0.0
