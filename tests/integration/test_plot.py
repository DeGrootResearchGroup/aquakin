"""The optional matplotlib ``sol.plot(...)`` helper (#151)."""

import jax.numpy as jnp
import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")   # optional `plot` extra
matplotlib.use("Agg")            # headless: no display needed
import matplotlib.pyplot as plt  # noqa: E402 - after matplotlib.use above

import aquakin  # noqa: E402 - after the importorskip above
from aquakin.plant.cstr import Aeration, CSTRUnit  # noqa: E402 - after the importorskip above
from aquakin.plant.errors import UnknownUnitError  # noqa: E402 - after the importorskip above
from aquakin.plant.plant import Plant  # noqa: E402 - after the importorskip above
from aquakin.plant.streams import StreamSeries  # noqa: E402 - after the importorskip above


@pytest.fixture(autouse=True)
def _close_figs():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def batch_solution():
    net = aquakin.load_model("asm1")
    reactor = aquakin.BatchReactor(net, aquakin.OperatingConditions(T=293.15))
    return reactor.solve(net.default_concentrations(),
                         t_span=(0.0, 2.0), t_eval=jnp.linspace(0.0, 2.0, 5))


def test_plot_single_species_labels_axes_with_units(batch_solution):
    ax = batch_solution.plot("SNH")
    assert ax.get_xlabel() == "time [d]"            # asm1 is a days model
    assert ax.get_ylabel() == "SNH [g_N/m³]"        # units from the model
    assert len(ax.lines) == 1


def test_plot_multiple_species_legends(batch_solution):
    ax = batch_solution.plot(["SNH", "SNO", "SS"])
    assert len(ax.lines) == 3
    assert ax.get_legend() is not None
    assert {t.get_text() for t in ax.get_legend().get_texts()} == {"SNH", "SNO", "SS"}


def test_plot_none_plots_every_species(batch_solution):
    ax = batch_solution.plot()
    assert len(ax.lines) == batch_solution.model.n_species


def test_plot_onto_supplied_axes_returns_it(batch_solution):
    fig, ax = plt.subplots()
    out = batch_solution.plot("SNH", ax=ax)
    assert out is ax


def test_plot_unknown_species_hints(batch_solution):
    with pytest.raises(KeyError, match="Did you mean"):
        batch_solution.plot("SNHH")


def test_plot_time_unit_follows_model():
    net = aquakin.load_model("ozone_bromate")        # a seconds model
    reactor = aquakin.BatchReactor(net, net.default_conditions())
    sol = reactor.solve(net.default_concentrations(), t_span=(0.0, 10.0),
                        t_eval=jnp.linspace(0.0, 10.0, 4))
    assert sol.plot("BrO3-").get_xlabel() == "time [s]"


def test_pfr_plot_uses_axial_position():
    net = aquakin.load_model("asm1")
    pfr = aquakin.PlugFlowReactor(
        net, aquakin.SpatialConditions.uniform(8, T=293.15),
        n_points=8, length=5.0, velocity=1.0)
    ax = pfr.solve(net.default_concentrations()).plot("SNH")
    assert ax.get_xlabel() == "axial position [m]"


def test_stream_series_plot():
    net = aquakin.load_model("asm1")
    t = jnp.array([0.0, 1.0, 2.0])
    C = jnp.stack([jnp.full((net.n_species,), 0.1 * (i + 1)) for i in range(3)])
    ss = StreamSeries(t=t, Q=jnp.full((3,), 5.0), C=C, model=net)
    ax = ss.plot("SNH")
    assert ax.get_xlabel() == "time [d]"
    assert ax.get_ylabel() == "SNH [g_N/m³]"


def _single_cstr_plant(net):
    plant = Plant("one", time_unit="d")
    plant.add_unit(CSTRUnit(name="tank", model=net, volume=2000.0,
                            input_port_names=["inlet"], conditions={"T": 293.15},
                            aeration=Aeration(kla=120.0, do_sat=8.0)))
    plant.add_influent("feed", net.influent({"SS": 200.0, "XS": 150.0,
                                             "SNH": 30.0, "SALK": 7.0}, Q=5000.0),
                       to="tank.inlet")
    return plant


@pytest.fixture(scope="module")
def plant_solution():
    plant = _single_cstr_plant(aquakin.load_model("asm1"))
    return plant.solve(t_span=(0.0, 3.0), t_eval=jnp.linspace(0.0, 3.0, 6))


def test_plant_solution_plot_by_unit(plant_solution):
    sol = plant_solution

    ax = sol.plot("tank", "SNH")
    assert ax.get_xlabel() == "time [d]"
    assert ax.get_ylabel() == "SNH [g_N/m³]"
    ax2 = sol.plot("tank", ["SNH", "SS"])
    assert len(ax2.lines) == 2 and ax2.get_legend() is not None
    # an unknown species on a real unit is hinted
    with pytest.raises(KeyError, match="Did you mean"):
        sol.plot("tank", "SNHH")


def test_plant_plot_of_an_unknown_unit_is_hinted_before_drawing(plant_solution):
    """An unknown unit raises the hinted ``UnknownUnitError`` (not a bare
    ``KeyError``), and no figure is left behind."""
    with pytest.raises(UnknownUnitError, match=r"Unknown unit 'tank2'.*Did you mean: tank\?"):
        plant_solution.plot("tank2", "SNH")
    assert plt.get_fignums() == []


def test_plant_plot_of_an_unknown_species_names_the_unit(plant_solution):
    """An unknown species names its unit and hints, before a figure is drawn."""
    with pytest.raises(KeyError, match=r"Unknown species 'SNHH' in unit 'tank'.*Did you mean"):
        plant_solution.plot("tank", ["SNH", "SNHH"])
    assert plt.get_fignums() == []


def test_plot_draws_each_species_trajectory_and_nothing_else(batch_solution):
    """The lines are the species' values at the solution's times, with their
    names and the styling passed; no title and no extra artists. (``plot`` is
    drawn through a ``ChartSpec``; this pins the figure it always drew.)"""
    ax = batch_solution.plot(["SNH", "SO"], lw=3, ls="--")
    for line, sp in zip(ax.lines, ["SNH", "SO"], strict=True):
        assert line.get_label() == sp
        assert (line.get_linewidth(), line.get_linestyle()) == (3, "--")
        assert line.get_marker() == "None"
        np.testing.assert_array_equal(line.get_xdata(), np.asarray(batch_solution.t))
        np.testing.assert_array_equal(line.get_ydata(), np.asarray(batch_solution.C_named(sp)))
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    assert [line.get_color() for line in ax.lines] == colours[:2]  # matplotlib's own cycle
    assert ax.get_title() == "" and len(ax.texts) == 0 and len(ax.patches) == 0
