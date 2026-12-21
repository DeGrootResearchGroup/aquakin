"""A plant solution remembers the parameter vector it was solved with, and is
read at it (``aquakin.plant.solution_parameters``).

The activated-sludge plant wastes the clarifier underflow less a 4000 m³/d RAS
pump, so its wastage flow is ``clarifier.underflow_Q - 4000``: 100 m³/d at the
default 4100, 300 at the 4300 it is solved with here. Read at the plant
defaults, the run's streams and figures would be another run's.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import IdealClarifier, PlantSolution, SetpointSplitter
from aquakin.plant.design import sludge_metrics
from aquakin.plant.saved.common import PARAMETERS_FILE
from aquakin.utils.result_files import read_named_values

FEED = {"SI": 30.0, "SS": 70.0, "XI": 50.0, "XS": 200.0, "XB_H": 30.0, "SNH": 30.0,
        "SND": 7.0, "XND": 10.0, "SALK": 7.0}
UNDERFLOW = 4300.0  # m³/d, against the default 4100: wastage 300 m³/d, not 100


@pytest.fixture(scope="module")
def solved(asm1):
    """The plant, its run at ``underflow_Q = 4300`` and ``kla = 100`` (half the
    default air) over two days, and that parameter vector."""
    plant = aquakin.Plant("works", time_unit="d")
    plant.add_unit(aquakin.CSTRUnit(
        "aeration", asm1, volume=3000.0, input_port_names=["feed", "ras"],
        conditions={"T": 288.15}, aeration=aquakin.Aeration(kla=200.0)))
    plant.add_unit(IdealClarifier("clarifier", asm1, underflow_Q=4100.0))
    plant.add_unit(SetpointSplitter("sludge_split", asm1, {"ras": 4000.0}, remainder_port="was"))
    plant.add_influent("feed", asm1.influent(FEED, Q=4000.0), to="aeration.feed")
    plant.connect("aeration", "clarifier")
    plant.connect("clarifier.underflow", "sludge_split")
    plant.connect("sludge_split.ras", "aeration.ras")
    plant.register_stream("effluent", "clarifier.overflow")
    plant.register_stream("wastage", "sludge_split.was")
    params = plant.parameter_values({"clarifier.underflow_Q": UNDERFLOW, "aeration.kla": 100.0})
    sol = plant.solve(t_span=(0.0, 2.0), t_eval=jnp.linspace(1.0, 2.0, 3), params=params)
    return plant, sol, params


def test_a_solution_holds_the_vector_it_was_solved_with(solved):
    plant, sol, params = solved
    np.testing.assert_array_equal(np.asarray(sol.params), np.asarray(params))
    assert float(sol.params[plant.parameter_index("clarifier.underflow_Q")]) == UNDERFLOW


def test_its_streams_and_figures_are_read_at_that_vector(solved):
    """Without ``params`` the wastage is the run's 300 m³/d, and the evaluation,
    the sludge figures and the mass balance are those read with the vector
    given explicitly, not the defaults' (100 m³/d, twice the air)."""
    plant, sol, params = solved
    np.testing.assert_allclose(np.asarray(sol.stream("wastage").Q), 300.0, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(plant.stream(sol, "wastage").Q), 300.0, rtol=1e-12)
    omitted, given = plant.evaluate(sol), plant.evaluate(sol, params)
    assert omitted.sludge["production"] == pytest.approx(given.sludge["production"], rel=1e-12)
    assert omitted.energy["aeration"] == pytest.approx(given.energy["aeration"], rel=1e-12)
    # Read at the defaults (possible only on a solution that holds no vector),
    # the kLa of 200 would double the aeration energy.
    bare = PlantSolution(t=sol.t, state=sol.state, plant=plant)
    at_defaults = plant.evaluate(bare, plant.default_parameters())
    assert at_defaults.energy["aeration"] == pytest.approx(2.0 * given.energy["aeration"], rel=1e-12)
    metrics = sludge_metrics(plant, sol, effluent_port="clarifier.overflow",
                             waste_port="sludge_split.was")
    explicit = sludge_metrics(plant, sol, params, effluent_port="clarifier.overflow",
                              waste_port="sludge_split.was")
    assert pytest.approx(explicit.SRT, rel=1e-12) == metrics.SRT
    assert plant.mass_balance(sol).summary() == plant.mass_balance(sol, params=params).summary()


def test_another_parameter_vector_is_refused_by_name(solved):
    """Reading the run at the defaults names the first parameter that differs
    (the kLa, before the underflow), with both values; the same vector is
    accepted, and its kinetic part alone, padded with the default kLa, is not."""
    plant, sol, params = solved
    with pytest.raises(ValueError, match=r"aeration\.kla is 100\.0 in the solve and 200\.0 in params"):
        plant.evaluate(sol, plant.default_parameters())
    with pytest.raises(ValueError, match="solved with different parameters"):
        sol.stream("wastage", plant.default_parameters())
    np.testing.assert_allclose(np.asarray(plant.stream(sol, "wastage", params).Q), 300.0, rtol=1e-12)
    n_kinetic = sum(name.startswith("asm1.") for name in plant.parameter_names())
    with pytest.raises(ValueError, match=r"aeration\.kla"):
        plant.stream(sol, "wastage", params[:n_kinetic])  # padded with the defaults' kLa


def test_a_solution_without_its_vector_needs_one_and_takes_it(solved):
    """A solution built by hand holds no vector: read without one it is
    refused, saying to pass it; passed, it is read at it."""
    plant, sol, params = solved
    bare = PlantSolution(t=sol.t, state=sol.state, plant=plant)
    with pytest.raises(ValueError, match="pass the vector it was solved with as params="):
        plant.stream(bare, "wastage")
    np.testing.assert_allclose(np.asarray(plant.stream(bare, "wastage", params).Q), 300.0, rtol=1e-12)


def test_a_vector_that_fits_the_plant_no_longer_is_refused(solved):
    """A solution holding one parameter more than the plant (solved before a
    setpoint was removed, say) is refused, counting both, whether or not
    ``params`` is given."""
    plant, sol, params = solved
    stale = PlantSolution(t=sol.t, state=sol.state, plant=plant,
                          params=jnp.concatenate([params, jnp.ones(1)]))
    n = len(plant.parameter_names())
    message = f"solved with {n + 1} parameters and the plant now has {n}: .* solve it again"
    with pytest.raises(ValueError, match=message):
        plant.stream(stale, "wastage")
    with pytest.raises(ValueError, match=message):
        plant.stream(stale, "wastage", params)


def test_forward_mode_sensitivity_reads_the_outputs_at_the_run_s_parameters(solved):
    """``dynamic_sensitivity``'s forward mode builds a solution from the
    sensitivity solve's states for ``output_fn``, read at the run's parameters:
    ``muA`` does not move the wastage flow, so the slope of the ammonia wasted
    is the run's 300 m³/d times that of its concentration (the defaults' 100,
    read before, gave a third). About 20 s, nearly all the one compile of the
    forward sensitivity solve both calls share."""
    plant, _, params = solved
    snh = plant.list_species("aeration").index("SNH")

    def wasted(scale_by_flow):
        def output(sol):
            wastage = sol.stream("wastage")
            return wastage.C[-1, snh] * (wastage.Q[-1] if scale_by_flow else 1.0)
        return output

    kw = dict(t_span=(0.0, 0.25), t_eval=jnp.array([0.25]), wrt=["asm1.muA"], mode="forward")
    load = float(plant.dynamic_sensitivity(params, output_fn=wasted(True), **kw)[0, 0])
    concentration = float(plant.dynamic_sensitivity(params, output_fn=wasted(False), **kw)[0, 0])
    assert concentration != 0.0
    assert load == pytest.approx(300.0 * concentration, rel=1e-12, abs=0)


def test_a_save_records_the_vector_it_was_solved_with(solved, tmp_path):
    plant, sol, _ = solved
    sol.save(tmp_path / "run", streams=["wastage"])
    saved = read_named_values(tmp_path / "run" / PARAMETERS_FILE)
    assert saved["clarifier.underflow_Q"] == UNDERFLOW
    assert saved["aeration.kla"] == 100.0


def test_a_traced_vector_is_kept_and_read_inside_the_trace(cstr_plant):
    """Solved inside ``jax.jit`` the stored vector is a tracer: the solution is
    read at it there (its value cannot be compared, so an explicit one is taken
    as given), and the result is the concrete solve's."""
    plant = cstr_plant
    k = plant.parameter_index(plant.parameter_names()[0])

    def outlet(rate, read_with):
        params = plant.default_parameters().at[k].set(rate)
        sol = plant.solve(t_span=(0.0, 50.0), t_eval=jnp.array([50.0]), params=params)
        return plant.stream(sol, "tank.out", params if read_with else None).C[-1, 0]

    concrete = float(outlet(0.2, False))
    assert float(jax.jit(outlet, static_argnums=1)(0.2, False)) == pytest.approx(concrete, rel=1e-6)
    assert float(jax.jit(outlet, static_argnums=1)(0.2, True)) == pytest.approx(concrete, rel=1e-6)
