"""A plant of only stateless units (#1616): an influent into an ideal clarifier.

Its state vector is empty and its outputs are algebraic in the influent, so
every entry point must carry an empty state through: the dynamic solve, the
steady state, the mass balance, the forward and reverse sensitivities, and a
simulate study (the editor's Simulate on a flowsheet mid-build). The hand answer
is the clarifier's split of a time-varying influent:

- underflow ``Q_u`` (fixed), overflow ``Q_o = Q_in - Q_u``;
- a particulate leaves in the overflow at ``(1 - eff)·X_in·Q_in / Q_o``;
- a soluble passes at its inlet concentration.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin import IntegratorConfig
from aquakin.plant import IdealClarifier, InfluentSeries, Plant, PlantObservable
from aquakin.plant.identifiability import plant_fisher_information
from aquakin.plant.influent import InfluentExpression
from aquakin.study import StudyError, run_study, study_mass_balance
from aquakin.study.form import simulation_study
from tests.helpers import write_study

Q_U = 100.0
EFF = 0.998
T_EVAL = jnp.linspace(0.0, 1.0, 9)


def _q_in(t):
    return 1000.0 + 200.0 * np.sin(2.0 * np.pi * t)


def _xs_in(t):
    return 100.0 + 50.0 * t


def _clarifier(plant, model):
    plant.add_unit(IdealClarifier(name="clar", model=model, underflow_Q=Q_U,
                                  capture_efficiency=EFF))


@pytest.fixture(scope="module")
def stateless(asm1):
    """An ideal clarifier fed ``Q = 1000 + 200 sin(2πt)``, ``XS = 100 + 50t``,
    ``SS = 50`` (g/m³, m³/d)."""
    plant = Plant("clarifier", time_unit="d")
    _clarifier(plant, asm1)
    feed = InfluentExpression(model=asm1, Q="1000 + 200*sin(2*pi*t)",
                              composition={"XS": "100 + 50*t", "SS": 50.0})
    plant.add_influent("feed", feed, to="clar.inlet")
    return plant


def _hand_overflow(t):
    """The overflow's ``(Q, XS)`` at times ``t``."""
    q_o = _q_in(t) - Q_U
    return q_o, (1.0 - EFF) * _xs_in(t) * _q_in(t) / q_o


def test_a_stateless_plant_solves_to_the_clarifier_split(asm1, stateless):
    """The solve carries an empty state, and the streams are the hand split of
    the time-varying influent at every saved time (a closed form: rtol 1e-12)."""
    sol = stateless.solve(t_span=(0.0, 1.0), t_eval=T_EVAL)
    assert sol.state.shape == (9, 0)
    t = np.asarray(T_EVAL)
    q_o, xs_o = _hand_overflow(t)
    over = stateless.stream(sol, "clar.overflow")
    under = stateless.stream(sol, "clar.underflow")
    xs, ss = asm1.species_index["XS"], asm1.species_index["SS"]
    np.testing.assert_allclose(over.Q, q_o, rtol=1e-12)
    np.testing.assert_allclose(over.C[:, xs], xs_o, rtol=1e-12)
    np.testing.assert_allclose(over.C[:, ss], 50.0, rtol=1e-12)
    np.testing.assert_allclose(under.Q, Q_U, rtol=1e-12)
    np.testing.assert_allclose(under.C[:, xs], EFF * _xs_in(t) * _q_in(t) / Q_U, rtol=1e-12)

    mb = stateless.mass_balance(sol, components=("COD",))
    assert mb["COD"].accumulation_by_unit == {}
    # in = out at every time, so only the trapezoid's arithmetic is left
    assert mb["COD"].outflow == pytest.approx(mb["COD"].inflow, rel=1e-12)


@pytest.mark.parametrize("method", ["steady_state", "run_to_steady_state"])
def test_a_stateless_plant_is_at_steady_state_from_the_start(asm1, stateless, method):
    """Both steady solvers accept the empty state as converged, by PTC itself
    (not its forward fall-back), and the streams there are the split at t = 0."""
    result = getattr(stateless, method)()
    assert bool(result.converged)
    assert result.state.shape == (0,)
    if method == "steady_state":
        assert result.method == "ptc"
        assert result.residual == 0.0
    out = stateless.outputs_at(0.0, result.state)[("clar", "overflow")]
    q_o, xs_o = _hand_overflow(0.0)
    assert float(out.Q) == pytest.approx(q_o, rel=1e-12)
    assert float(out.C[asm1.species_index["XS"]]) == pytest.approx(xs_o, rel=1e-12)


@pytest.mark.parametrize("colored", ["auto", True])
def test_a_stateless_plants_gradient_is_the_closed_form(asm1, stateless, colored):
    """``jax.grad`` through the solve (the stable discrete adjoint, with and
    without its coloured Jacobian) of the overflow XS summed over the saved
    times, by the capture efficiency: ``-Σ XS_in·Q_in / Q_o``."""
    idx = stateless.parameter_index("clar.capture_efficiency")
    xs = asm1.species_index["XS"]
    integrator = IntegratorConfig(colored_jacobian=colored)

    def loss(params):
        sol = stateless.solve(t_span=(0.0, 1.0), t_eval=T_EVAL, params=params,
                              integrator=integrator)
        return jnp.sum(stateless.stream(sol, "clar.overflow", params).C[:, xs])

    g = jax.grad(loss)(stateless.default_parameters())
    t = np.asarray(T_EVAL)
    expected = -np.sum(_xs_in(t) * _q_in(t) / (_q_in(t) - Q_U))
    assert float(g[idx]) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_a_stateless_plants_fisher_information_is_the_closed_form(stateless, mode):
    """The Fisher information of the capture efficiency from the overflow XS
    (sigma 2) is ``Σ (dXS/deff)² / 4`` with ``dXS/deff = -XS_in·Q_in/Q_o``: the
    forward mode runs the staggered sensitivity solve and the coloured
    Jacobian on the empty state."""
    info = plant_fisher_information(
        stateless, [PlantObservable("clar.overflow", ["XS"])], T_EVAL,
        ["clar.capture_efficiency"], sigma=2.0, mode=mode,
        transforms={"clar.capture_efficiency": "none"},
    )
    t = np.asarray(T_EVAL)
    d = -_xs_in(t) * _q_in(t) / (_q_in(t) - Q_U)
    assert info.matrix[0, 0] == pytest.approx(np.sum(d**2) / 4.0, rel=1e-10)


# --- the editor's Simulate: a study of the flowsheet ---------------------------


@pytest.fixture
def clarifier_project(tmp_path, asm1):
    """A project whose flowsheet is a constant influent into an ideal clarifier."""
    plant = Plant("clarifier", time_unit="d")
    _clarifier(plant, asm1)
    plant.add_influent("feed", InfluentSeries.constant(asm1, Q=1000.0, XS=100.0, SS=50.0),
                       to="clar.inlet")
    plant.to_spec(tmp_path / "flowsheet.yaml")
    return tmp_path


TIME = {"t_span": [0, 1], "t_eval": {"start": 0, "stop": 1, "num": 5}}


def test_the_editors_simulate_runs_a_stateless_flowsheet(clarifier_project):
    """The editor's Simulate (``simulation_study``) of an influent into a
    clarifier runs, at steady state and in time, and its outlets are the split;
    the run's mass balance, rebuilt from the saved results, closes with in = out."""
    from aquakin.study import read_named_values, read_trajectory

    settings = simulation_study(clarifier_project / "flowsheet.yaml")
    steady = write_study(clarifier_project, "steady", settings)
    assert run_study(steady).state == "fresh"
    streams = read_named_values(steady / "results" / "streams.yaml")
    assert streams["clar.overflow"]["Q"] == pytest.approx(900.0, rel=1e-12)
    assert streams["clar.overflow"]["XS"] == pytest.approx(
        (1.0 - EFF) * 100.0 * 1000.0 / 900.0, rel=1e-12)

    in_time = write_study(clarifier_project, "in_time", {**settings, "time": TIME})
    assert run_study(in_time).state == "fresh"
    t, columns = read_trajectory(in_time / "results" / "streams.csv")
    np.testing.assert_allclose(t, np.linspace(0.0, 1.0, 5))
    np.testing.assert_allclose(columns["clar.underflow.XS"], EFF * 100.0 * 1000.0 / Q_U,
                               rtol=1e-12)
    reply = study_mass_balance(in_time, components=("COD",))
    cod = reply["components"]["COD"]
    assert reply["window"] == [0.0, 1.0]
    assert cod["inflow"] == pytest.approx(1000.0 * 1.0 * 150.0, rel=1e-12)
    assert cod["outflow"] == pytest.approx(cod["inflow"], rel=1e-12)
    assert cod["accumulation_by_unit"] == {}


def test_a_balance_of_a_run_that_saved_no_series_says_to_save_the_outlets(clarifier_project):
    """A stateless plant's run saved over time has its times only in the
    streams or measurements it saved: with neither, the balance says to save
    the outlets, and a run that does so balances."""
    bare = write_study(clarifier_project, "bare",
                       {"kind": "simulate", "streams": [], "boundaries": False, "time": TIME})
    run_study(bare)
    with pytest.raises(StudyError, match=r"mass balance: it is computed at the times the "
                                         r"run saved.*run it with boundaries: true"):
        study_mass_balance(bare)
    advised = write_study(clarifier_project, "advised",
                          {"kind": "simulate", "streams": [], "boundaries": True, "time": TIME})
    run_study(advised)
    cod = study_mass_balance(advised, components=("COD",))["components"]["COD"]
    assert cod["inflow"] == pytest.approx(150000.0, rel=1e-12)
    assert cod["outflow"] == pytest.approx(cod["inflow"], rel=1e-12)


def test_a_balance_of_a_run_that_saved_only_measurements_reads_their_times(clarifier_project):
    """With no streams saved, the times come from the measurements."""
    measured = write_study(clarifier_project, "measured", {
        "kind": "simulate", "streams": [], "boundaries": False, "time": TIME,
        "observables": [{"stream": "clar.overflow", "channels": ["Q"]}],
    })
    run_study(measured)
    reply = study_mass_balance(measured, components=("COD",))
    assert reply["window"] == [0.0, 1.0]
    assert reply["components"]["COD"]["outflow"] == pytest.approx(150000.0, rel=1e-12)
