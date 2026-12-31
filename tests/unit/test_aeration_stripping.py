"""Dissolved gases co-stripped with oxygen by ``Aeration(stripped=...)``.

Each listed gas gets the mass-transfer term ``ratio * kLa_O2 * (sat - C)`` in the
tank's balance, with ``kLa_O2`` the fixed open-loop kLa or, under DO control, the
controller signal times the tank's gain. Covers the spec, the per-species vectors
and transfer term in both modes, the temperature correction, and, on a one-tank
plant with a small toy model, the steady state, the mass balance of the stripped
gas, the agreement of ``direct_n2o_emission`` with the in-solve flux, and the
gradient through the solve against its closed form.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.core.temperature import arrhenius_factor
from aquakin.plant import Aeration
from aquakin.plant.bsm import direct_n2o_emission
from aquakin.plant.cstr import CSTRUnit, aeration_transfer, delivered_kla, vectors_at_parameters
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.plant import Plant
from aquakin.plant.results import PlantSolution

FIXTURE = Path(__file__).parent.parent / "fixtures" / "stripped_gas_model.yaml"

V = 1000.0  # m3
Q = 2000.0  # m3/d
KLA = 120.0  # 1/d
RATIO = 0.9
SN2O_IN = 2.0  # g N/m3


@pytest.fixture(scope="module")
def toy():
    return aquakin.load_model_from_file(FIXTURE)


def _tank(model, aeration, name="tank", T=293.15):
    return CSTRUnit(
        name=name,
        model=model,
        volume=V,
        input_port_names=["in"],
        conditions={"T": T},
        aeration=aeration,
    )


# --- spec ---------------------------------------------------------------------


def test_stripped_spec_normalizes_to_triples():
    a = Aeration(kla=KLA, stripped={"SN2O": 1.0, "SNO": (0.8, 0.01)})
    assert a.stripped == (("SN2O", 1.0, 0.0), ("SNO", 0.8, 0.01))
    hash(a)  # stays hashable (frozen dataclass)
    assert Aeration(kla=KLA).stripped == ()


@pytest.mark.parametrize(
    "stripped, match",
    [
        ({"SO": 1.0}, "aerated species itself"),
        ({"SN2O": -1.0}, "ratio"),
        ({"SN2O": (1.0, -0.1)}, "saturation"),
    ],
)
def test_stripped_spec_validation(stripped, match):
    with pytest.raises(ValueError, match=match):
        Aeration(kla=KLA, stripped=stripped)


def test_stripped_spec_accepts_normalized_triples():
    triples = (("SN2O", 1.0, 0.0), ("SNO", 0.8, 0.01))
    assert Aeration(kla=KLA, stripped=triples).stripped == triples
    # Normalizing is idempotent, so a spec can be rebuilt from another's field.
    a = Aeration(kla=KLA, stripped={"SN2O": 1.0})
    assert Aeration(kla=KLA, stripped=a.stripped) == a


@pytest.mark.parametrize(
    "stripped, match",
    [
        ((("SN2O", 1.0),), "triples"),  # a pair, not a triple
        (("SN2O",), "triples"),  # a bare name
        ((("SN2O", 1.0, 0.0), ("SN2O", 0.5, 0.0)), "repeat"),
    ],
)
def test_stripped_triples_validation(stripped, match):
    with pytest.raises(ValueError, match=match):
        Aeration(kla=KLA, stripped=stripped)


def test_unknown_stripped_species_raises(toy):
    with pytest.raises(ValueError, match="stripped gas 'SNO'"):
        _tank(toy, Aeration(kla=KLA, stripped={"SNO": 1.0}))


# --- vectors and transfer term ------------------------------------------------


def test_oxygen_settings_as_parameters_leave_a_gases_saturation(toy):
    """Setting the oxygen saturation (9 x 0.95 x 0.9) and ``alpha`` from the
    parameter vector moves neither the stripped gas's saturation nor its ratio."""
    built = _tank(toy, Aeration(kla=KLA, stripped={"SN2O": (RATIO, 0.3)}))._av
    av = vectors_at_parameters(built, 9.0, 0.95, 0.6, 0.9)
    idx = toy.species_index
    assert float(av.sat_vec[idx["SN2O"]]) == 0.3
    assert float(av.sat_vec[idx["SO"]]) == pytest.approx(9.0 * 0.95 * 0.9, rel=1e-12)
    assert av.alpha == 0.6
    assert av.stripped == built.stripped


def test_open_loop_gas_kla_is_ratio_times_o2_kla(toy):
    tank = _tank(toy, Aeration(kla=KLA, alpha=0.5, stripped={"SN2O": RATIO}))
    i_o, i_g = toy.species_index["SO"], toy.species_index["SN2O"]
    process = tank.kla_vector(process_water=True)
    assert float(process[i_o]) == pytest.approx(0.5 * KLA)
    assert float(process[i_g]) == pytest.approx(0.5 * KLA * RATIO)
    assert float(tank.kla_vector()[i_g]) == pytest.approx(KLA * RATIO)
    assert float(tank.saturation_vector[i_g]) == 0.0
    C = toy.default_concentrations()
    transfer = aeration_transfer(tank._av, C, None, None, toy)
    assert float(transfer[i_g]) == pytest.approx(-0.5 * KLA * RATIO * float(C[i_g]))
    # Species that are neither oxygen nor stripped see no transfer.
    assert float(transfer[toy.species_index["SN2"]]) == 0.0


def test_closed_loop_gas_reads_signal_times_gain_times_ratio(toy):
    tank = _tank(toy, Aeration(do_setpoint=2.0, gain=0.5, stripped={"SN2O": RATIO}))
    signal = "_aer_tank_kla"
    assert tank.required_signals == (signal,)  # one signal, not one per gas
    kla = tank.kla_vector({signal: 200.0})
    assert float(kla[toy.species_index["SN2O"]]) == pytest.approx(200.0 * 0.5 * RATIO, rel=1e-15)
    C = toy.default_concentrations()
    transfer = aeration_transfer(tank._av, C, None, {signal: jnp.asarray(200.0)}, toy)
    i_o, i_g = toy.species_index["SO"], toy.species_index["SN2O"]
    assert float(transfer[i_g]) == pytest.approx(-200.0 * 0.5 * RATIO * float(C[i_g]))
    assert float(transfer[i_o]) == pytest.approx(200.0 * 0.5 * (8.0 - float(C[i_o])))


def test_closed_loop_gas_follows_the_corrected_kla(toy):
    """A gas co-stripped under a signal-driven kLa rides on the process kLa:
    ``signal * gain * ratio * alpha * theta**(T - ref_T)``, toward its
    uncorrected saturation."""
    aer = Aeration(do_setpoint=2.0, gain=0.5, alpha=0.6, temperature_correction=True,
                   stripped={"SN2O": (RATIO, 0.3)})
    tank = _tank(toy, aer)
    C = jnp.zeros(toy.n_species)
    T = aer.ref_T + 10.0
    transfer = aeration_transfer(tank._av, C, T, {"_aer_tank_kla": jnp.asarray(200.0)}, toy)
    expected = 200.0 * 0.5 * RATIO * 0.6 * aer.kla_theta**10.0 * 0.3
    assert float(transfer[toy.species_index["SN2O"]]) == pytest.approx(expected, rel=1e-12)


def test_temperature_correction_scales_gas_kla_not_gas_saturation(toy):
    aer = Aeration(kla=KLA, temperature_correction=True, stripped={"SN2O": (RATIO, 0.3)})
    tank = _tank(toy, aer)
    i_o, i_g = toy.species_index["SO"], toy.species_index["SN2O"]
    C = jnp.zeros(toy.n_species)
    T = aer.ref_T + 10.0
    transfer = aeration_transfer(tank._av, C, T, None, toy)
    theta = aer.kla_theta**10.0
    # Gas: theta-scaled kLa, uncorrected saturation.
    assert float(transfer[i_g]) == pytest.approx(KLA * RATIO * theta * 0.3)
    # Oxygen: still gets the C_s(T) saturation correction (lower when warm).
    assert float(transfer[i_o]) < KLA * theta * 8.0


def test_kla_temperature_factor_is_the_rate_constants_arrhenius_factor(toy):
    """The kLa correction is the one ``arrhenius_factor`` the rate constants use,
    bit for bit: at some temperatures ``theta**dT`` and ``exp(ln(theta)*dT)`` differ
    in the last place, so an inline power would give a different kLa. Which ones
    depends on the JAX version, so this looks at many."""
    aer = Aeration(kla=KLA, alpha=0.6, temperature_correction=True)
    tank = _tank(toy, aer)
    i_o = toy.species_index["SO"]
    spellings_differ = False
    for T in jnp.arange(278.17, 298.0, 0.5):
        got = float(delivered_kla(tank._av, T, None, toy, KLA)[i_o])
        factor = arrhenius_factor(T, aer.ref_T, jnp.log(aer.kla_theta))
        assert got == float(jnp.asarray(KLA * 0.6) * factor)
        inline = aer.kla_theta ** (T - aer.ref_T)
        spellings_differ |= float(jnp.asarray(KLA * 0.6) * inline) != got
    # The two spellings do differ somewhere here, so the equality above can fail.
    assert spellings_differ


# --- one-tank plant ------------------------------------------------------------


def _plant(model, aeration, T=293.15, time_unit="d"):
    plant = Plant("strip", time_unit=time_unit)
    plant.add_unit(_tank(model, aeration, T=T))
    C_in = model.concentrations({"SS": 200.0, "SO": 0.0, "SN2O": SN2O_IN, "SN2": 0.0})
    influent = InfluentSeries(
        t=jnp.asarray([0.0, 100.0]),
        Q=jnp.full((2,), Q),
        C=jnp.tile(C_in, (2, 1)),
        model=model,
    )
    plant.add_influent("feed", influent, to="tank.in")
    return plant


def _solve(plant, params=None, t_end=5.0, n=11, y0=None):
    """Solve over ``t_end`` on ``n`` saves. Runs of one plant with the same ``n``
    share its compiled solve, whatever their span."""
    return plant.solve(
        t_span=(0.0, t_end),
        t_eval=jnp.linspace(0.0, t_end, n),
        params=params,
        y0=y0,
        rtol=1e-8,
        atol=1e-9,
    )


@pytest.fixture(scope="module")
def open_loop_plant(toy):
    """The one-tank plant at a fixed kLa, 293.15 K. The tests solve it; none
    changes it."""
    return _plant(toy, Aeration(kla=KLA, stripped={"SN2O": RATIO}))


def test_open_loop_steady_state_matches_analytic(toy, open_loop_plant):
    sol = _solve(open_loop_plant)
    k_n = float(toy.default_parameters()[toy.param_index["n2o_reduction.k_n"]])
    # Steady CSTR balance: Q (C_in - C) = V (k_n + ratio kLa) C.
    expected = Q * SN2O_IN / (Q + V * (k_n + RATIO * KLA))
    assert float(sol.C_named("tank", "SN2O")[-1]) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("closed_loop", [False, True])
def test_stripped_gas_mass_balance_and_emission(toy, open_loop_plant, closed_loop, warm):
    """The balance closes and ``direct_n2o_emission`` equals the in-solve
    stripped N; ``warm`` runs the tank 10 K above ``ref_T`` with the aeration
    temperature correction on, which both must apply as the solve does."""
    corrected = {"temperature_correction": True} if warm else {}
    aer = (
        Aeration(do_setpoint=2.0, stripped={"SN2O": RATIO}, **corrected)
        if closed_loop
        else Aeration(kla=KLA, stripped={"SN2O": RATIO}, **corrected)
    )
    if closed_loop or warm:
        plant = _plant(toy, aer, T=303.15 if warm else 293.15)
    else:
        plant = open_loop_plant
    # Settle first, then balance a window from the settled state: the balance's
    # flux integrals are trapezoids over the saved times, which a fast start-up
    # transient would under-resolve.
    settled = _solve(plant, t_end=5.0).final_state
    sol = _solve(plant, t_end=1.0, y0=settled)

    # The effluent is named: the DO sensor tap also reads tank.out, so it is not
    # a dangling (terminal) output of the closed-loop plant.
    mb = plant.mass_balance(sol, components=("N", "COD"), effluent_ports=["tank.out"])
    assert mb["N"].relative_imbalance == pytest.approx(0.0, abs=1e-6)
    assert mb["COD"].relative_imbalance == pytest.approx(0.0, abs=1e-6)

    # The stripped N (g over the window) is the time integral of the in-solve
    # flux, which direct_n2o_emission time-averages (kg N/d) from the tank's own
    # ratio. So they agree, and the gas term is all stripping (the toy model
    # makes no N gas by reaction).
    t = sol.t
    emission = direct_n2o_emission(plant, sol)  # kg N/d
    stripped_g = mb.gas_detail["stripped_N"]
    assert stripped_g > 0.0
    assert emission * 1e3 * float(t[-1] - t[0]) == pytest.approx(stripped_g, rel=1e-6)
    assert mb["N"].gas == pytest.approx(stripped_g, rel=1e-9)

    if closed_loop:
        # The controller holds DO, and the gas kLa follows the controlled kLa:
        # at the end, flux / C == ratio * signal.
        sig = plant.signals_at(sol.t_native[-1], sol.state[-1])["_aer_tank_kla"]
        c_g = float(sol.C_named("tank", "SN2O")[-1])
        assert float(sol.C_named("tank", "SO")[-1]) == pytest.approx(2.0, abs=1e-3)
        tank = plant.units["tank"]
        C_end = plant.states_by_unit(sol.final_state)["tank"]
        transfer = aeration_transfer(tank._av, C_end, None, {"_aer_tank_kla": sig}, toy)
        assert float(transfer[toy.species_index["SN2O"]]) == pytest.approx(
            -RATIO * float(sig) * c_g, rel=1e-9
        )


def _stripped_n_and_emission(plant):
    """The mass balance's stripped N (g) and ``direct_n2o_emission`` over a
    one-unit window of the stripping one-tank ``plant``."""
    sol = _solve(plant, t_end=1.0, n=11)
    mb = plant.mass_balance(sol, components=("N",), effluent_ports=["tank.out"])
    return plant, sol, mb.gas_detail["stripped_N"], direct_n2o_emission(plant, sol)


@pytest.mark.parametrize("time_unit, per_day", [("d", 1.0), ("h", 24.0)])
def test_direct_n2o_emission_is_per_day_whatever_the_plant_clock(
    toy, open_loop_plant, time_unit, per_day
):
    """The emission is kg N/d on a plant in days or hours: times the window in
    days it is the stripped N the mass balance counts (grams, independent of
    the clock)."""
    plant = open_loop_plant
    if time_unit != plant.time_unit:
        plant = _plant(toy, plant.units["tank"].aeration, time_unit=time_unit)
    assert plant.time_unit == time_unit
    _, sol, stripped_g, emission = _stripped_n_and_emission(plant)
    assert stripped_g > 0.0
    window_days = float(sol.t[-1] - sol.t[0]) / per_day
    assert emission * 1e3 * window_days == pytest.approx(stripped_g, rel=1e-9)


def test_direct_n2o_emission_without_a_plant_clock_is_per_clock_unit(tmp_path):
    """A plant with no time unit (its model gives no units on its rate
    constants, so none can be inferred) is reported per unit of its clock,
    since there is no day to convert to."""
    text = FIXTURE.read_text().replace("stripped_gas_toy", "undated_stripped_gas_toy")
    text = text.replace('        units: "g/m3/d"\n', "").replace('        units: "1/d"\n', "")
    path = tmp_path / "undated.yaml"
    path.write_text(text)
    model = aquakin.load_model_from_file(path)
    with pytest.warns(FutureWarning, match="created without time_unit"):
        plant = _plant(model, Aeration(kla=KLA, stripped={"SN2O": RATIO}), time_unit=None)
        plant, sol, stripped_g, emission = _stripped_n_and_emission(plant)
    assert plant.time_unit is None
    assert stripped_g > 0.0
    window = float(sol.t[-1] - sol.t[0])
    assert emission * 1e3 * window == pytest.approx(stripped_g, rel=1e-9)


def test_gradient_through_stripping_solve_matches_closed_form(open_loop_plant):
    """Open loop, the dissolved N2O settles (rate ``Q/V + k_n + ratio kLa``, so
    within 2 d it is steady to machine precision) at
    ``C = Q C_in / (Q + V (k_n + ratio kLa))``, whence
    ``dC/dk_n = -Q C_in V / (Q + V (k_n + ratio kLa))**2``."""
    plant = open_loop_plant
    p0 = plant.default_parameters()
    idx = plant.parameter_index("stripped_gas_toy.n2o_reduction.k_n")

    def final_n2o(p):
        sol = _solve(plant, params=p, t_end=2.0, n=3)
        return sol.C_named("tank", "SN2O")[-1]

    g = jax.grad(final_n2o)(p0)
    k_n = float(p0[idx])
    expected = -Q * SN2O_IN * V / (Q + V * (k_n + RATIO * KLA)) ** 2
    assert float(g[idx]) == pytest.approx(expected, rel=1e-6)


_NO_COMPOSITION = """
model: {name: no_composition_toy, version: "1.0", description: "test", references: []}
species:
  - {name: SS, units: "g_COD/m3", default_concentration: 1.0}
  - {name: SO, units: "g_O2/m3",  default_concentration: 1.0}
conditions: [{name: T, units: K, default: 293.15}]
reactions:
  - name: respiration
    rate: "k * [SS]"
    parameters: {k: {value: 1.0}}
    stoichiometry: {SS: -1, SO: -1}
"""


def test_mass_balance_without_any_composition_raises(tmp_path):
    # No shipped table and no declared species composition: the balance has no
    # content to dot with, so the shipped-table KeyError propagates.
    path = tmp_path / "no_composition.yaml"
    path.write_text(_NO_COMPOSITION)
    model = aquakin.load_model_from_file(path)
    plant = Plant("bare", time_unit="d")
    plant.add_unit(_tank(model, Aeration(kla=KLA)))
    C_in = model.concentrations({"SS": 10.0, "SO": 0.0})
    influent = InfluentSeries(
        t=jnp.asarray([0.0, 100.0]), Q=jnp.full((2,), Q), C=jnp.tile(C_in, (2, 1)), model=model
    )
    plant.add_influent("feed", influent, to="tank.in")
    sol = _solve(plant, t_end=0.1, n=3)
    with pytest.raises(KeyError, match="No shipped composition table for model 'no_composition_toy'"):
        plant.mass_balance(sol, components=("COD",), effluent_ports=["tank.out"])


# --- a model whose oxygen is not "SO" -----------------------------------------
#
# ``asm3_2step_n2o`` names dissolved oxygen ``SO2``. The post-solve kLa
# reconstruction behind ``direct_n2o_emission`` (and the aeration energy) must
# read the oxygen species each tank's ``Aeration`` names, for the aerated tank
# and for the unaerated one in front of it.


def _so2_tank(model, aeration, name="tank", volume=V):
    return CSTRUnit(
        name=name,
        model=model,
        volume=volume,
        input_port_names=["in"],
        conditions={"T": 293.15, "pH": 7.0},
        aeration=aeration,
    )


def _so2_plant(model, aeration):
    """An unaerated tank ``anox`` (V/2) feeding the aerated ``tank`` (V)."""
    plant = Plant("so2", time_unit="d")
    plant.add_unit(_so2_tank(model, None, name="anox", volume=V / 2))
    plant.add_unit(_so2_tank(model, aeration))
    plant.connect("anox.out", "tank.in")
    C_in = model.default_concentrations().at[model.species_index["SN2O"]].set(SN2O_IN)
    influent = InfluentSeries(
        t=jnp.asarray([0.0, 100.0]),
        Q=jnp.full((2,), Q),
        C=jnp.tile(C_in, (2, 1)),
        model=model,
    )
    plant.add_influent("feed", influent, to="anox.in")
    return plant


def test_oxygen_kla_reads_the_aerations_oxygen_species(asm3_2step_n2o):
    tank = _so2_tank(asm3_2step_n2o, Aeration(kla=KLA, species="SO2", stripped={"SN2O": RATIO}))
    assert float(tank.oxygen_kla()) == KLA
    assert tank.stripped_gases == {"SN2O": RATIO}
    assert float(_so2_tank(asm3_2step_n2o, None).oxygen_kla()) == 0.0
    controlled = _so2_tank(asm3_2step_n2o, Aeration(do_setpoint=2.0, species="SO2", gain=0.5))
    assert float(controlled.oxygen_kla({"_aer_tank_kla": 100.0})) == 50.0
    with pytest.raises(ValueError, match="closed-loop aeration control"):
        controlled.oxygen_kla()


@pytest.fixture(scope="module")
def so2_stripping_run(asm3_2step_n2o):
    """``(plant, solution)`` of :func:`_so2_plant` stripping N2O at a fixed kLa,
    over one day. Two tests read it; neither changes it."""
    aer = Aeration(kla=KLA, species="SO2", stripped={"SN2O": RATIO})
    plant = _so2_plant(asm3_2step_n2o, aer)
    return plant, _solve(plant, t_end=1.0)


def test_direct_n2o_emission_open_loop_so2_matches_hand_flux(so2_stripping_run):
    plant, sol = so2_stripping_run
    # By hand: only the aerated tank strips, at RATIO * KLA * SN2O * V (g N/d),
    # time-averaged over the window by the trapezoid rule, in kg N/d.
    t = np.asarray(sol.t)
    flux = RATIO * KLA * np.asarray(sol.C_named("tank", "SN2O")) * V * 1e-3
    expected = np.trapezoid(flux, t) / (t[-1] - t[0])
    assert expected > 0.1
    assert direct_n2o_emission(plant, sol) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("stripped, kla_ratio", [(None, None), ({"SN2O": RATIO}, 0.5)])
def test_direct_n2o_emission_estimates_gas_the_solve_did_not_strip(
    request, asm3_2step_n2o, stripped, kla_ratio
):
    """A tank that keeps its N2O in the solve, or an explicit ``kla_ratio``,
    gives the post-solve estimate ``ratio * kLa * SN2O * V`` (ratio 1 by
    default), not the in-solve transfer."""
    if stripped is None:
        plant = _so2_plant(asm3_2step_n2o, Aeration(kla=KLA, species="SO2"))
        sol = _solve(plant, t_end=1.0)
    else:
        plant, sol = request.getfixturevalue("so2_stripping_run")
        assert plant.units["tank"].stripped_gases == stripped
    t = np.asarray(sol.t)
    ratio = 1.0 if kla_ratio is None else kla_ratio
    flux = ratio * KLA * np.asarray(sol.C_named("tank", "SN2O")) * V * 1e-3
    expected = np.trapezoid(flux, t) / (t[-1] - t[0])
    assert expected > 0.1
    got = direct_n2o_emission(plant, sol, kla_ratio=kla_ratio)
    assert got == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("unit, per_g", [("g_N/m3", 1.0), ("kg_N/m3", 1e-3)])
def test_an_estimated_emission_is_driven_by_the_excess_over_saturation(tmp_path, unit, per_g):
    """At 0.5 g N/m3 over a saturation of 0.1, a ratio of 0.5 strips
    ``0.5 kLa (0.5 - 0.1) V`` g N/d, whichever unit the model holds N2O in."""
    path = tmp_path / "gas.yaml"
    old = '{name: SN2O, units: "g_N/m3"'
    text = FIXTURE.read_text()
    assert old in text
    path.write_text(text.replace(old, f'{{name: SN2O, units: "{unit}"'))
    model = aquakin.load_model_from_file(path)
    plant = _plant(model, Aeration(kla=KLA, stripped={"SN2O": (RATIO, 0.1 * per_g)}))
    state = plant.initial_state().at[model.species_index["SN2O"]].set(0.5 * per_g)
    held = PlantSolution(
        t=jnp.asarray([0.0, 1.0]),
        state=jnp.tile(state, (2, 1)),
        plant=plant,
        params=plant.default_parameters(),
    )
    expected = 0.5 * KLA * (0.5 - 0.1) * V * 1e-3
    assert direct_n2o_emission(plant, held, kla_ratio=0.5) == pytest.approx(expected, rel=1e-12)


def test_direct_n2o_emission_closed_loop_so2_equals_stripped_n(asm3_2step_n2o):
    aer = Aeration(do_setpoint=2.0, species="SO2", stripped={"SN2O": RATIO})
    plant = _so2_plant(asm3_2step_n2o, aer)
    sol = _solve(plant, t_end=1.0, n=11)
    # The emission is the N2O the solve stripped: the stripped-N gas term of the
    # nitrogen balance. The balance closes to the trapezoid accuracy of 11 saved
    # times over the start-up transient.
    mb = plant.mass_balance(sol, components=("N",), effluent_ports=["tank.out"])
    assert mb["N"].relative_imbalance == pytest.approx(0.0, abs=1e-3)
    stripped_g = mb.gas_detail["stripped_N"]
    assert stripped_g > 100.0
    emission = direct_n2o_emission(plant, sol)  # kg N/d over a one-day window
    assert emission * 1e3 == pytest.approx(stripped_g, rel=1e-9)
