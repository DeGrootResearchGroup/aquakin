"""BSM2 performance-evaluation tests (EQI / OCI).

Exercises ``evaluate_bsm2``: the wiring from a solved BSM2 plant to the
headline Effluent Quality Index and Operational Cost Index. The open-loop solve
is the session-scoped ``bsm2_open_loop_10d`` (``tests/integration/conftest.py``),
shared with ``test_bsm2_control.py``; the open-vs-closed-loop
comparison that the control work motivates is demonstrated in
``examples/bsm2_evaluation.py``.
"""

import jax.numpy as jnp
import pytest

import aquakin
from aquakin.plant.aeration_system import AerationSystem, required_airflow
from aquakin.plant.bsm import (
    BSM2Evaluation,
    bsm2_constant_influent,
    bsm2_parameters,
    bsm2_warm_start,
    build_bsm2,
    evaluate_bsm2,
)
from aquakin.plant.mixer import MixerUnit
from aquakin.plant.results import PlantSolution


@pytest.fixture(scope="module")
def evaluated(bsm2_open_loop_10d):
    """Evaluate the shared 10-day open-loop BSM2 solve (``conftest.py``) once."""
    plant, sol, params = bsm2_open_loop_10d
    return plant, sol, params, evaluate_bsm2(plant, sol, params)


def test_evaluation_terms_finite_and_positive(evaluated):
    _, _, _, ev = evaluated
    assert isinstance(ev, BSM2Evaluation)
    # Strictly positive terms.
    for name, val in (
        ("eqi", ev.eqi),
        ("aeration_energy", ev.aeration_energy),
        ("pumping_energy", ev.pumping_energy),
        ("mixing_energy", ev.mixing_energy),
        ("sludge_production", ev.sludge_production),
        ("carbon_mass", ev.carbon_mass),
        ("methane_production", ev.methane_production),
    ):
        assert jnp.isfinite(val), f"{name} not finite: {val}"
        assert val > 0.0, f"{name} not positive: {val}"
    # Non-negative / finite terms.
    assert jnp.isfinite(ev.heating_energy) and ev.heating_energy >= 0.0
    assert jnp.isfinite(ev.oci)


def test_aerated_tanks_detected(evaluated):
    """The three aerobic reactors are the ones whose aeration is counted."""
    _, _, _, ev = evaluated
    assert ev.aerated_tanks == ["tank3", "tank4", "tank5"]


def test_aeration_system_replaces_AE_with_blower_energy(evaluated):
    """With a diffuser/blower design, evaluate_bsm2 reports the mechanistic blower
    energy as AE and the total air flow, and the OCI uses it -- while the default
    (correlation) path is unchanged (#279)."""
    from aquakin import AerationSystem

    plant, sol, params, ev_default = evaluated
    syst = AerationSystem(depth=5.0, sote=0.20)
    ev = evaluate_bsm2(plant, sol, params, aeration_system=syst)
    # air flow reported, AE is the (different) blower model, both finite/positive
    assert ev.air_flow is not None and ev.air_flow > 0.0
    assert jnp.isfinite(ev.aeration_energy) and ev.aeration_energy > 0.0
    assert ev.aeration_energy != pytest.approx(ev_default.aeration_energy)
    # OCI swapped only the AE term: OCI - AE matches the default
    assert (ev.oci - ev.aeration_energy) == pytest.approx(
        ev_default.oci - ev_default.aeration_energy, rel=1e-6
    )
    assert "blower" in ev.report()
    # default path untouched
    assert ev_default.air_flow is None


def test_aeration_energy_matches_fixed_kla(evaluated):
    """For the open-loop plant kLa is fixed, so the aeration energy equals the
    closed-form ``S_sat / (1.8e3) * Σ_i V_i kLa_i`` independent of the horizon."""
    from aquakin.plant.bsm.bsm2 import (
        BSM2_DO_SATURATION,
        BSM2_KLA,
        BSM2_TANK_VOLUMES,
    )

    _, _, _, ev = evaluated
    expected = (
        BSM2_DO_SATURATION / 1800.0 * sum(BSM2_TANK_VOLUMES[i] * BSM2_KLA[i] for i in range(5))
    )
    assert ev.aeration_energy == pytest.approx(expected, rel=1e-6)


def test_aeration_energy_reads_the_kla_parameters(evaluated):
    """The aeration energy is computed on the ``"<tank>.kla"`` parameters it is
    given, not the builder's fixed kLa: doubling ``tank4.kla`` adds
    ``S_sat / 1800 * V_4 * kLa_4``."""
    from aquakin.plant.bsm.bsm2 import (
        BSM2_DO_SATURATION,
        BSM2_KLA,
        BSM2_TANK_VOLUMES,
    )

    plant, sol, params, ev = evaluated
    full = plant._coerce_params(params)
    doubled = full.at[plant.parameter_index("tank4.kla")].set(2.0 * BSM2_KLA[3])
    # The same states read at another kLa: a solution that holds no vector
    # (``sol`` refuses one other than its own).
    bare = PlantSolution(t=sol.t, state=sol.state, plant=plant)
    ev2 = evaluate_bsm2(plant, bare, doubled)
    added = BSM2_DO_SATURATION / 1800.0 * BSM2_TANK_VOLUMES[3] * BSM2_KLA[3]
    assert ev2.aeration_energy == pytest.approx(ev.aeration_energy + added, rel=1e-6)


def test_mixing_energy_counts_anoxic_reactors_and_digester(evaluated):
    """Open-loop: only the anoxic reactors (kLa=0) and the always-mixed digester
    contribute; ``ME = 24 * 0.005 * (V_anoxic + V_digester)``."""
    from aquakin.plant.bsm.bsm2 import BSM2_DIGESTER_VOLUME, BSM2_TANK_VOLUMES

    _, _, _, ev = evaluated
    v_anoxic = BSM2_TANK_VOLUMES[0] + BSM2_TANK_VOLUMES[1]  # tanks 1, 2
    expected = 24.0 * 0.005 * (v_anoxic + BSM2_DIGESTER_VOLUME)
    assert ev.mixing_energy == pytest.approx(expected, rel=1e-6)


def test_carbon_mass_matches_dose(evaluated):
    """Carbon mass = carbon flow x source concentration (kg COD/d)."""
    from aquakin.plant.bsm.bsm2 import BSM2_CARBON_CONC, BSM2_CARBON_FLOW

    _, _, _, ev = evaluated
    assert ev.carbon_mass == pytest.approx(BSM2_CARBON_FLOW * BSM2_CARBON_CONC / 1000.0, rel=1e-6)


def test_oci_is_full_bsm2_sum(evaluated):
    """OCI = AE + PE + ME + 3*sludge + 3*carbon - 6*methane
    + max(0, HE - 7*methane) (Gernaey et al. 2014)."""
    _, _, _, ev = evaluated
    expected = (
        ev.aeration_energy
        + ev.pumping_energy
        + ev.mixing_energy
        + 3.0 * ev.sludge_production
        + 3.0 * ev.carbon_mass
        - 6.0 * ev.methane_production
        + max(0.0, ev.heating_energy - 7.0 * ev.methane_production)
    )
    assert ev.oci == pytest.approx(expected, rel=1e-9)


def test_eqi_consistent_with_effluent(evaluated):
    """A nitrifying plant has low effluent ammonia and a positive EQI dominated
    by the nitrate term -- a sanity bound rather than a published value."""
    _, _, _, ev = evaluated
    assert ev.effluent["SNH"] < 5.0  # nitrified
    assert ev.effluent["SNO"] > 1.0  # nitrate present
    assert ev.eqi > 0.0


def test_signals_at_open_loop_is_empty(evaluated):
    """An open-loop plant publishes no control signals."""
    plant, sol, params, _ = evaluated
    assert plant.signals_at(sol.t[0], sol.state[0], params) == {}


# ----- GHG / cost reporting on the same solve -----------------------------


def test_direct_n2o_zero_without_n2o_state(evaluated):
    """The ASM1 BSM2 plant does not resolve N2O, so the direct N2O emission is
    exactly 0 (there is no nitrous oxide in the model to strip)."""
    from aquakin.plant.bsm import direct_n2o_emission

    plant, sol, params, _ = evaluated
    assert direct_n2o_emission(plant, sol, params) == 0.0


def test_carbon_footprint_from_evaluation(evaluated):
    """The carbon footprint builds off the evaluation's energy and methane: the
    energy term equals AE+PE+ME * grid factor; the biogas credit subtracts."""
    _, _, _, ev = evaluated
    fp = aquakin.carbon_footprint(
        ev.total_energy(),
        grid_factor=0.4,
        n2o_emission=0.0,
        methane_production=ev.methane_production,
        ch4_fugitive_fraction=0.01,
    )
    assert fp.energy_co2e == pytest.approx(0.4 * ev.total_energy())
    assert fp.ch4_fugitive == pytest.approx(0.01 * ev.methane_production)
    assert jnp.isfinite(fp.total_co2e)


def test_operating_cost_from_evaluation(evaluated):
    """The OPEX builds off the evaluation's physical flows; with positive prices
    and a digester the biogas credit is non-zero."""
    _, _, _, ev = evaluated
    oc = aquakin.operating_cost(
        energy_kwh_per_d=ev.total_energy(),
        carbon_kg_cod_per_d=ev.carbon_mass,
        sludge_kg_tss_per_d=ev.sludge_production,
        methane_kg_per_d=ev.methane_production,
        factors=aquakin.CostFactors(),
    )
    assert oc.biogas_credit > 0.0
    assert jnp.isfinite(oc.total_per_day)


def test_evaluation_kpis_and_comparison(evaluated):
    """A BSM2Evaluation exposes kpis(); kpi_comparison tabulates two side by
    side with the union of columns."""
    _, _, _, ev = evaluated
    assert "EQI (kg/d)" in ev.kpis()
    assert ev.kpis()["Energy (kWh/d)"] == pytest.approx(ev.total_energy())
    kc = aquakin.kpi_comparison({"baseline": ev, "same": ev})
    assert kc.names == ["baseline", "same"]
    assert kc.best("EQI (kg/d)") in ("baseline", "same")


# ----- OCI-component metric kernels (no plant solve) ----------------------


def test_mixing_energy_kernel():
    """Only reactors below the kLa threshold (plus the digester) are mixed; the
    energy is the time-fraction-weighted volume times 24*unit."""
    from aquakin.plant.metrics import mixing_energy

    t = jnp.array([0.0, 1.0])
    # Two reactors: one always unaerated (kLa=0), one always aerated (kLa=100).
    kla = jnp.array([[0.0, 100.0], [0.0, 100.0]])
    volumes = jnp.array([1500.0, 3000.0])
    me = mixing_energy(t, kla, volumes, digester_volume=3400.0)
    expected = 24.0 * 0.005 * (1500.0 + 3400.0)  # aerated reactor excluded
    assert me == pytest.approx(expected, rel=1e-9)


def test_pumping_energy_bsm2_kernel():
    from aquakin.plant.metrics import pumping_energy_bsm2

    t = jnp.array([0.0, 1.0])
    flows = {
        "internal": jnp.array([100.0, 100.0]),
        "ras": jnp.array([50.0, 50.0]),
        "dewatering_underflow": jnp.array([10.0, 10.0]),
    }
    pe = pumping_energy_bsm2(t, flows)
    assert pe == pytest.approx(0.004 * 100 + 0.008 * 50 + 0.004 * 10, rel=1e-9)


def test_carbon_mass_kernel():
    from aquakin.plant.metrics import carbon_mass

    t = jnp.array([0.0, 1.0])
    cm = carbon_mass(t, jnp.array([2.0, 2.0]), carbon_conc=400000.0)
    assert cm == pytest.approx(2.0 * 400000.0 / 1000.0, rel=1e-9)  # 800 kg COD/d


def test_heating_energy_kernel():
    from aquakin.plant.metrics import heating_energy

    t = jnp.array([0.0, 1.0])
    Q = jnp.array([100.0, 100.0])
    he = heating_energy(t, Q, T_feed_C=15.0, T_target_C=35.0)
    expected = 24.0 * (35.0 - 15.0) * 100.0 * 1000.0 * 4.186 / 86400.0
    assert he == pytest.approx(expected, rel=1e-9)


def test_oci_bsm2_methane_offsets_heating():
    """When methane covers the heating demand, the heating term contributes 0."""
    from aquakin.plant.metrics import operational_cost_index_bsm2

    # heating - 7*methane = 100 - 7*50 < 0 -> max(0, ...) = 0.
    oci = operational_cost_index_bsm2(
        aeration=10, pumping=5, mixing=3, sludge_production=2, carbon=1, methane=50, heating=100
    )
    assert oci == pytest.approx(10 + 5 + 3 + 3 * 2 + 3 * 1 - 6 * 50 + 0.0, rel=1e-9)


# ----- single-point (steady-state) degeneracy (issue #180) -----------------
# run_to_steady_state returns a one-point solution; every time-averaged kernel
# must then return the INSTANTANEOUS value (the average of a constant), not crash
# (ZeroDivisionError, the bug) nor a spurious zero.


def test_aeration_energy_single_point_is_instantaneous():
    from aquakin.plant.metrics import aeration_energy

    t1 = jnp.array([5.0])  # one saved time
    kla = jnp.array([[240.0, 84.0]])  # (1, 2)
    volumes = jnp.array([1333.0, 1333.0])
    ae = aeration_energy(t1, kla, volumes, saturation=8.0)
    expected = 8.0 / 1800.0 * (240.0 * 1333.0 + 84.0 * 1333.0)
    assert ae == pytest.approx(expected, rel=1e-9)
    # ... and equals the multi-point limit of a constant trajectory.
    t2 = jnp.array([5.0, 6.0])
    ae2 = aeration_energy(t2, jnp.tile(kla, (2, 1)), volumes, saturation=8.0)
    assert ae == pytest.approx(ae2, rel=1e-9)


def test_time_averaged_kernels_single_point_dont_crash():
    from aquakin.plant.metrics import (
        carbon_mass,
        heating_energy,
        mixing_energy,
        pumping_energy,
        pumping_energy_bsm2,
    )

    t1 = jnp.array([3.0])
    assert pumping_energy(
        t1, jnp.array([100.0]), jnp.array([50.0]), jnp.array([10.0])
    ) == pytest.approx(0.004 * 100 + 0.008 * 50 + 0.05 * 10, rel=1e-9)
    assert pumping_energy_bsm2(t1, {"internal": jnp.array([100.0])}) == pytest.approx(
        0.004 * 100, rel=1e-9
    )
    assert carbon_mass(t1, jnp.array([2.0]), carbon_conc=400000.0) == pytest.approx(
        2.0 * 400000.0 / 1000.0, rel=1e-9
    )  # 800 kg COD/d
    he = heating_energy(t1, jnp.array([100.0]), T_feed_C=15.0, T_target_C=35.0)
    assert he == pytest.approx(24.0 * 20.0 * 100.0 * 1000.0 * 4.186 / 86400.0, rel=1e-9)
    # One reactor unaerated, one aerated, at a single instant.
    me = mixing_energy(
        t1, jnp.array([[0.0, 100.0]]), jnp.array([1500.0, 3000.0]), digester_volume=3400.0
    )
    assert me == pytest.approx(24.0 * 0.005 * (1500.0 + 3400.0), rel=1e-9)


def test_eqi_single_point_is_instantaneous(bsm2_asm1):
    from aquakin.plant.metrics import effluent_quality_index

    C0 = bsm2_asm1.concentrations({"XS": 10.0, "SS": 5.0, "SNO": 8.0, "SNH": 2.0})
    C = C0[None, :]  # (1, n_species)
    t1 = jnp.array([4.0])
    Q = jnp.array([18000.0])
    eqi1 = effluent_quality_index(t1, C, Q, bsm2_asm1)
    # Equals the constant-trajectory two-point average.
    eqi2 = effluent_quality_index(jnp.array([4.0, 5.0]), jnp.tile(C, (2, 1)), jnp.tile(Q, 2), bsm2_asm1)
    assert jnp.isfinite(eqi1) and eqi1 > 0.0
    assert eqi1 == pytest.approx(eqi2, rel=1e-9)


def test_effluent_averages_single_point(bsm2_asm1):
    from aquakin.plant.metrics import effluent_averages

    C0 = bsm2_asm1.concentrations({"XS": 10.0, "SS": 5.0, "SNO": 8.0, "SNH": 2.0})
    avg = effluent_averages(jnp.array([4.0]), C0[None, :], jnp.array([18000.0]), bsm2_asm1)
    assert avg["SNH"] == pytest.approx(2.0, rel=1e-9)
    assert avg["SNO"] == pytest.approx(8.0, rel=1e-9)
    assert all(jnp.isfinite(v) for v in avg.values())


# --- labeled EQI/OCI report (#153) -- fast, no solve --------------------------

_EFF = {"COD": 48.2, "BOD": 2.7, "TSS": 12.5, "TKN": 4.6, "SNH": 1.2, "SNO": 8.9}


def test_bsm2_report_is_labeled_with_units_and_breakdown():
    from aquakin.plant.bsm import BSM2Evaluation

    ev = BSM2Evaluation(
        eqi=6123.4,
        oci=0.0,
        aeration_energy=3784.2,
        pumping_energy=1689.0,
        mixing_energy=768.0,
        sludge_production=2280.5,
        carbon_mass=800.0,
        methane_production=1010.3,
        heating_energy=4200.0,
        effluent=_EFF,
        aerated_tanks=["tank3", "tank4", "tank5"],
    )
    r = ev.report()
    assert str(ev) == r  # __str__ delegates
    # headline labels + units
    for token in (
        "BSM2 performance indices",
        "EQI",
        "OCI",
        "kg poll.-units/d",
        "kWh/d",
        "kg TSS/d",
        "kg COD/d",
        "kg CH4/d",
        "g COD/m³",
    ):
        assert token in r, token
    # the OCI formula and the caveat (oci_note) are always shown
    assert "AE + PE + ME + 3*sludge" in r
    assert "Note:" in r and "Gernaey" in r
    # the methane term shows its negative (credit) contribution
    assert f"{-6.0 * 1010.3:12.1f}".strip() in r
    # every aerated reactor is named
    assert "tank3, tank4, tank5" in r


def test_bsm1_report_is_labeled_and_str_delegates():
    from aquakin.plant.bsm import BSM1Evaluation

    ev = BSM1Evaluation(
        eqi=6443.2,
        oci=3341.4 + 388.2 + 240.0 + 5.0 * 2082.3,
        aeration_energy=3341.4,
        pumping_energy=388.2,
        sludge_production=2082.3,
        mixing_energy=240.0,
        effluent=_EFF,
        aerated_tanks=["tank3", "tank4", "tank5"],
    )
    r = str(ev)
    assert "BSM1 performance indices" in r
    assert "AE + PE + ME + 5*sludge" in r and "Copp 2002" in r
    assert "Mixing energy" in r
    assert "kWh/d" in r and "kg TSS/d" in r and "kg poll.-units/d" in r
    # the OCI equals the sum of the displayed contributions
    assert ev.oci == pytest.approx(
        ev.aeration_energy + ev.pumping_energy + ev.mixing_energy + 5.0 * ev.sludge_production
    )


# ----- Report / kpi branches reachable without a solve --------------------


def test_bsm2_report_shows_blower_label_and_airflow():
    """The `air_flow is not None` (blower aeration) report branch."""
    from aquakin.plant.bsm import BSM2Evaluation

    ev = BSM2Evaluation(
        eqi=6123.4,
        oci=0.0,
        aeration_energy=3784.2,
        pumping_energy=1689.0,
        mixing_energy=768.0,
        sludge_production=2280.5,
        carbon_mass=800.0,
        methane_production=1010.3,
        heating_energy=4200.0,
        effluent=_EFF,
        aerated_tanks=["tank3", "tank4", "tank5"],
        air_flow=54321.0,
    )
    r = ev.report()
    assert "blower" in r
    assert "air flow" in r


def test_bsm1_report_shows_blower_label_and_airflow():
    from aquakin.plant.bsm import BSM1Evaluation

    ev = BSM1Evaluation(
        eqi=6443.2,
        oci=0.0,
        aeration_energy=3341.4,
        pumping_energy=388.2,
        sludge_production=2082.3,
        mixing_energy=240.0,
        effluent=_EFF,
        aerated_tanks=["tank3", "tank4", "tank5"],
        air_flow=12345.0,
    )
    r = ev.report()
    assert "blower" in r
    assert "air flow" in r


def test_evaluation_kpis_direct_and_nan_effluent_fallback():
    """`kpis()` / `total_energy()` on a directly-constructed evaluation, with the
    empty-effluent NaN fallback (no solve)."""
    import math

    from aquakin.plant.bsm import BSM2Evaluation

    def _isnan(v):
        try:
            return math.isnan(float(v))
        except (TypeError, ValueError):
            return False

    ev = BSM2Evaluation(
        eqi=1.0,
        oci=2.0,
        aeration_energy=3.0,
        pumping_energy=4.0,
        mixing_energy=5.0,
        sludge_production=6.0,
        carbon_mass=7.0,
        methane_production=8.0,
        heating_energy=9.0,
    )
    assert ev.total_energy() == pytest.approx(3.0 + 4.0 + 5.0)
    k = ev.kpis()
    energy = [v for key, v in k.items() if "Energy" in key]
    assert energy and energy[0] == pytest.approx(12.0)
    # effluent defaulted to {} -> the effluent-derived KPIs fall back to NaN.
    assert any(_isnan(v) for v in k.values())


def test_digester_gas_requires_adm1_digester():
    """`plant.digester_gas` raises on a plant with no ADM1 digester -- reached
    before any solution is read, so no solve is needed."""
    from aquakin.plant.bsm import build_bsm1

    plant = build_bsm1()
    with pytest.raises(ValueError, match="digester"):
        plant.digester_gas(None)


def test_eqi_weights_are_copp_alex_standard(bsm2_asm1):
    """EQI uses the updated BSM1 / BSM2 weights (Alex et al. 2008: TSS 2, COD 1,
    BOD 2, TKN 30, NO 10), not the original BSM1 ones (Copp 2002: TKN 20,
    NO 20). Guards against a regression in the nitrogen weighting,
    which otherwise leaves the effluent concentrations correct while the
    aggregate index is wrong."""
    from aquakin.plant.metrics import (
        derived_BOD,
        derived_COD,
        derived_TKN,
        derived_TSS,
        effluent_quality_index,
    )

    C = bsm2_asm1.concentrations(
        {
            "SI": 28.0,
            "SS": 5.0,
            "XI": 10.0,
            "XS": 8.0,
            "XB_H": 12.0,
            "SNH": 2.0,
            "SNO": 7.0,
            "SND": 1.0,
            "XND": 1.5,
        }
    )
    Ctraj = jnp.stack([C, C])
    t = jnp.array([0.0, 1.0])
    Q = jnp.array([1.0e4, 1.0e4])
    tss = float(derived_TSS(Ctraj, bsm2_asm1)[0])
    cod = float(derived_COD(Ctraj, bsm2_asm1)[0])
    bod = float(derived_BOD(Ctraj, bsm2_asm1)[0])
    tkn = float(derived_TKN(Ctraj, bsm2_asm1)[0])
    sno = float(C[bsm2_asm1.species_index["SNO"]])
    expected = 1.0e4 * (2.0 * tss + 1.0 * cod + 2.0 * bod + 30.0 * tkn + 10.0 * sno) / 1000.0
    got = effluent_quality_index(t, Ctraj, Q, bsm2_asm1)
    assert got == pytest.approx(expected, rel=1e-9)



def test_time_unit_override_leaves_bsm2_metrics_unchanged(bsm2_asm1, adm1):
    """The DO-controlled kLa history, the digester-feed temperature and the
    biogas COD read the control signals and streams at native time and
    integrate per-native-unit rates, so a solution reported in hours gives the
    same values as the same solution in days. No solve: a two-point solution at
    the warm-start state of the closed-loop plant, with a temperature-carrying
    influent so the feed temperature is read from the streams."""
    import numpy as np

    from aquakin.plant.aeration_history import kla_history
    from aquakin.plant.balance import _biogas_cod
    from aquakin.plant.biogas import digester_feed_temperature
    from aquakin.plant.bsm import bsm2_warm_start
    from aquakin.plant.bsm.bsm2 import BSM2_CONSTANT_INFLUENT_T
    from aquakin.plant.plant import PlantSolution

    plant = build_bsm2(bsm2_asm1, adm1, do_control=True)
    plant.add_influent("feed", bsm2_constant_influent(bsm2_asm1, T=BSM2_CONSTANT_INFLUENT_T))
    params = bsm2_parameters(bsm2_asm1, adm1)
    y0 = bsm2_warm_start(plant)
    states = jnp.stack([y0, y0])
    days = PlantSolution(t=jnp.asarray([0.0, 1.0]), state=states, plant=plant, params=params)
    hours = PlantSolution(
        t=jnp.asarray([0.0, 24.0]), state=states, plant=plant, _requested_time_unit="h",
        params=params,
    )
    np.testing.assert_allclose(np.asarray(hours.t_native), [0.0, 1.0])

    tanks = plant.activated_sludge_reactors(require_volume=True)
    kla = kla_history(plant, days, params, tanks)
    assert kla.shape == (2, len(tanks)) and np.all(np.isfinite(kla))
    np.testing.assert_allclose(kla_history(plant, hours, params, tanks), kla)

    # Every stream carries the influent temperature (K), not the 35 °C fallback.
    np.testing.assert_allclose(
        digester_feed_temperature(plant, hours, params, 35.0), BSM2_CONSTANT_INFLUENT_T - 273.15
    )

    cod_days = _biogas_cod(plant, days, params)
    assert cod_days > 0.0
    assert _biogas_cod(plant, hours, params) == pytest.approx(cod_days, rel=1e-12)


def test_bsm2_wrapper_on_held_states_scores_the_bypass_and_its_cost_index(bsm2_asm1, adm1):
    """``evaluate_bsm2`` on three held states of a bypass plant (no solve).

    The OCI is the published BSM2 sum of the components it returns, and the
    effluent BOD is the flow-weighted mix of the treated overflow (BOD5 =
    0.25 of its biodegradable COD) and the bypassed raw influent (0.65).
    About 20 s, almost all of it one compile of the stream sweep: the only
    fast-tier test of the BSM2 wrapper's wiring, which the slow suite
    otherwise covers alone.
    """
    from aquakin.plant.bsm.bsm2 import BSM2_CONSTANT_INFLUENT_T, InfluentBypass
    from aquakin.plant.metrics import _composition
    from aquakin.plant.results import PlantSolution

    plant = build_bsm2(bsm2_asm1, adm1, bypass=InfluentBypass(threshold=10000.0))
    plant.add_influent("feed", bsm2_constant_influent(bsm2_asm1, T=BSM2_CONSTANT_INFLUENT_T))
    # A unit of the user's on the way out.
    plant.add_unit(MixerUnit("outfall", ["in"], bsm2_asm1))
    plant.connect("effluent_mix.out", "outfall.in")
    params = bsm2_parameters(bsm2_asm1, adm1)
    y0 = bsm2_warm_start(plant)
    t = jnp.asarray([0.0, 0.5, 1.0])
    sol = PlantSolution(t=t, state=jnp.stack([y0 * (1.0 + 0.01 * i) for i in range(3)]), plant=plant, params=params)
    ev = evaluate_bsm2(plant, sol, params)

    net_heating = max(0.0, ev.heating_energy - 7.0 * ev.methane_production)
    oci = (
        ev.aeration_energy
        + ev.pumping_energy
        + ev.mixing_energy
        + 3.0 * ev.sludge_production
        + 3.0 * ev.carbon_mass
        - 6.0 * ev.methane_production
        + net_heating
    )
    assert ev.oci == pytest.approx(oci, rel=1e-12)

    _, _, f_P = _composition(bsm2_asm1, plant._params_for_unit("tank1", params))

    def bod_load(stream, factor):
        C = stream.C_named
        biodegradable = C("SS") + C("XS") + (1.0 - f_P) * (C("XB_H") + C("XB_A"))
        return factor * biodegradable * stream.Q

    treated = plant.stream(sol, "settler.overflow", params)
    bypassed = plant.stream(sol, "bypass_split.bypass", params)
    assert float(jnp.min(bypassed.Q)) > 0.0
    load = jnp.trapezoid(bod_load(treated, 0.25) + bod_load(bypassed, 0.65), t)
    flow = jnp.trapezoid(treated.Q + bypassed.Q, t)
    assert ev.effluent["BOD"] == pytest.approx(float(load / flow), rel=1e-10)

    # The same water further on is scored the same.
    further = evaluate_bsm2(plant, sol, params, effluent_port="outfall.out")
    assert further.effluent["BOD"] == pytest.approx(ev.effluent["BOD"], rel=1e-12)
    assert further.eqi == pytest.approx(ev.eqi, rel=1e-12)

    # A named port is scored as the stream it is: the treated overflow alone holds
    # no bypassed sewage, and the bypass alone is all sewage.
    weights = {"COD": 1.0, "BOD": 2.0, "TSS": 2.0, "TKN": 30.0, "SNO": 10.0}
    for port, stream, factor in (("settler.overflow", treated, 0.25), ("bypass_split.bypass", bypassed, 0.65)):
        alone = evaluate_bsm2(plant, sol, params, effluent_port=port)
        flow = jnp.trapezoid(stream.Q, t)
        bod = float(jnp.trapezoid(bod_load(stream, factor), t) / flow)
        # The averages take each interval's mean flow times its mean concentration, not
        # the trapezoid of the product: 1e-8 apart where both change by about 1 %.
        assert alone.effluent["BOD"] == pytest.approx(bod, rel=1e-6)
        load = sum(w * alone.effluent[k] for k, w in weights.items()) * float(flow) * 1e-3
        assert alone.eqi == pytest.approx(load, rel=1e-6)


def test_the_bypassed_flow_is_followed_through_the_plants_connections():
    """What a port carries comes from the wiring, not its name: a storm tank on the
    bypass holds bypassed water only, and the treated overflow holds none."""
    from types import SimpleNamespace

    from aquakin.plant.bsm.evaluation import _carries

    def link(from_unit, from_port, to_unit):
        return SimpleNamespace(from_unit=from_unit, from_port=from_port, to_unit=to_unit)

    plant = SimpleNamespace(connections=[
        link(None, "feed", "bypass_split"),
        link("bypass_split", "to_plant", "settler"),
        link("bypass_split", "bypass", "storm_tank"),
        link("storm_tank", "out", "effluent_mix"),
        link("settler", "overflow", "effluent_mix"),
        link("effluent_mix", "out", "outfall"),
    ])
    carried = {
        port: [_carries(plant, port, source) for source in ("settler.overflow", "bypass_split.bypass")]
        for port in ("settler.overflow", "bypass_split.bypass", "storm_tank.out", "effluent_mix.out", "outfall.out", "bypass_split.to_plant")
    }
    assert carried == {
        "settler.overflow": [True, False],
        "bypass_split.bypass": [False, True],
        "storm_tank.out": [False, True],
        "effluent_mix.out": [True, True],
        "outfall.out": [True, True],
        "bypass_split.to_plant": [False, False],
    }


def test_the_settings_given_reach_the_bsm2_evaluation(bsm2_asm1, adm1):
    """On a held state whose streams carry no temperature: the aeration energy is
    proportional to the oxygen saturation given, the heating to the digester's
    35 degC less the feed temperature given, and a blower design gives an air
    flow, with its own energy in the correlation's place."""
    plant = build_bsm2(bsm2_asm1, adm1)
    plant.add_influent("feed", bsm2_constant_influent(bsm2_asm1))
    params = bsm2_parameters(bsm2_asm1, adm1)
    y0 = bsm2_warm_start(plant)
    held = PlantSolution(t=jnp.asarray([0.0, 1.0]), state=jnp.stack([y0, y0]), plant=plant, params=params)

    default = evaluate_bsm2(plant, held, params)
    assert default.air_flow is None
    other = evaluate_bsm2(plant, held, params, do_saturation=9.0, digester_feed_T_C=25.0)
    assert other.aeration_energy == pytest.approx(default.aeration_energy * 9.0 / 8.0, rel=1e-12)
    assert other.heating_energy == pytest.approx(default.heating_energy * (35.0 - 25.0) / (35.0 - 15.0), rel=1e-9)

    system = AerationSystem(depth=4.0)
    blown = evaluate_bsm2(plant, held, params, aeration_system=system)
    air = sum(
        float(required_airflow(plant.units[n].oxygen_kla(), plant.units[n].volume, system))
        for n in default.aerated_tanks
    )
    assert blown.air_flow == pytest.approx(air, rel=1e-9)
    assert blown.oci - default.oci == pytest.approx(blown.aeration_energy - default.aeration_energy, rel=1e-6)
    assert blown.aeration_energy != pytest.approx(default.aeration_energy, rel=1e-3)
