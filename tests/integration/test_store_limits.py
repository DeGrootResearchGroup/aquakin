"""A steady state past a store's declared maximum warns (#1821).

A population's ``store_limits`` give the largest ratio of a store to its
biomass that the model's rates are written for (``aquakin.core.populations``).
The plant's steady solvers and the reactors' ``steady_state`` warn with a
``StoreLimitWarning`` when the state they return is past one, read at the run's
parameters; not when the state sits at the maximum (within
``STORE_LIMIT_RTOL``), nor for a population that has almost washed out (below
``WASHED_OUT_FRACTION`` of the largest biomass). The rates never read the
declaration, so it changes no number.
"""

import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.core.populations import (
    STORE_LIMIT_RTOL,
    WASHED_OUT_FRACTION,
    StoreLimitWarning,
    store_limit_excesses,
    warn_past_store_limits,
)
from aquakin.integrate.dispersed_flow import TanksInSeries
from aquakin.plant import InfluentSeries, Plant, RatioSplitter
from aquakin.plant.cstr import CSTRUnit

#: A store S filled towards ``level``; P's limit on S/X is ``fmax``. The rates
#: never read ``fmax``: S/X settles at level / X whatever it is.
MODEL = """
model: {name: stores, version: "1.0", description: "A store filled towards a set level.", references: []}
species:
  - {name: X, units: g/m3, default_concentration: 100.0}
  - {name: S, units: g/m3, default_concentration: 0.0}
  - {name: Y, units: g/m3, default_concentration: 1000.0}
  - {name: Z, units: g/m3, default_concentration: 1.0}
conditions:
  - {name: T, units: K, default: 293.15}
parameters:
  level: {value: 60.0, units: g/m3}
  fmax: {value: 0.5, units: "-"}
populations:
  - {name: P, biomass: X, stores: [S], substrates: [Z], store_limits: {S: fmax}}
  - {name: H, biomass: Y, substrates: [Z]}
reactions:
  - name: fill
    rate: "k * (level - [S])"
    parameters:
      k: {value: 1.0, units: "1/d"}
    stoichiometry: {S: +1}
"""


def _load(tmp_path: Path, text: str = MODEL):
    path = tmp_path / "stores.yaml"
    path.write_text(text)
    return aquakin.load_model_from_file(path)


@pytest.fixture
def model(tmp_path):
    return _load(tmp_path)


def _tank(model, **start):
    plant = Plant("stores", time_unit="d")
    plant.add_unit(
        CSTRUnit(name="tank", model=model, volume=1.0, input_port_names=["inlet"], conditions={"T": 293.15})
    )
    C0 = model.concentrations(start)
    feed = InfluentSeries(t=jnp.asarray([0.0, 1.0]), Q=jnp.zeros(2), C=jnp.tile(C0, (2, 1)), model=model)
    plant.add_influent("feed", feed, to="tank.inlet")
    # A stateless unit downstream, which the check passes over.
    plant.add_unit(RatioSplitter(name="split", output_port_ratios={"a": 0.5, "b": 0.5}, model=model))
    plant.connect("tank", "split")
    return plant, plant.initial_state({"tank": C0})


def _store_warnings(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    return result, [str(w.message) for w in caught if issubclass(w.category, StoreLimitWarning)]


@pytest.mark.parametrize("solver", ["steady_state", "run_to_steady_state"])
def test_a_plant_steady_state_past_a_store_limit_warns(model, solver):
    """S/X settles at 0.6, past fmax = 0.5: both plant steady solvers warn,
    naming the unit, the population, the ratio and the parameter, and point
    the warning at the caller."""
    plant, y0 = _tank(model)
    with pytest.warns(StoreLimitWarning) as record:
        result = getattr(plant, solver)(y0=y0)
    assert result.converged
    message = str(record[0].message)
    assert "in unit 'tank', population P's S/X is 0.6, above its maximum fmax = 0.5" in message
    assert record[0].filename == __file__
    assert aquakin.StoreLimitWarning is StoreLimitWarning


def test_the_limit_is_read_at_the_run_parameters_and_at_the_maximum_is_quiet(model):
    """With fmax raised to 0.7 at the run's parameters the same state is
    within its limit; with level = 50 the store settles on fmax = 0.5 exactly
    (to the solve's tolerance), which is where a store that fills stops: no
    warning for either."""
    plant, y0 = _tank(model)
    raised = plant.default_parameters().at[plant.parameter_index("stores.fmax")].set(0.7)
    _, found = _store_warnings(lambda: plant.steady_state(raised, y0=y0))
    assert found == []
    at_max = plant.default_parameters().at[plant.parameter_index("stores.level")].set(50.0)
    result, found = _store_warnings(lambda: plant.steady_state(at_max, y0=y0))
    S, X = (float(result.state[model.species_index[n]]) for n in ("S", "X"))
    ratio = S / X
    assert ratio == pytest.approx(0.5, rel=1e-6)
    assert found == []


def test_a_washed_out_population_is_not_checked(model):
    """X at 0.05 against Y = 1000 (below a thousandth of the largest biomass)
    has S/X far past its limit, but has washed out: no warning. At ten times
    the floor it is checked."""
    p = model.default_parameters()
    floor = WASHED_OUT_FRACTION * 1000.0
    for X, flagged in ((0.5 * floor, False), (10 * floor, True)):
        C = model.concentrations({"X": X, "S": 60.0, "Y": 1000.0})
        assert bool(store_limit_excesses(model, C, p)) is flagged


def test_the_tolerance_at_the_maximum():
    """Just inside ``limit * (1 + STORE_LIMIT_RTOL)`` is at the maximum; just
    outside is past it."""
    m = aquakin.load_model("asm2d_tud")
    p = m.default_parameters()
    fmax = float(p[m.param_index["fGLY_max"]])

    def past(ratio):
        C = m.concentrations({"XPAO": 100.0, "XH": 1000.0, "XGLY": 100.0 * ratio, "XPP": 1.0})
        return [e.store for e in store_limit_excesses(m, C, p)]

    assert past(fmax * (1 + 0.5 * STORE_LIMIT_RTOL)) == []
    assert past(fmax * (1 + 2 * STORE_LIMIT_RTOL)) == ["XGLY"]


@pytest.mark.parametrize(
    ("name", "limits"),
    [
        ("asm2d_tud", {"XPP": "fPP_max", "XGLY": "fGLY_max"}),
        ("asm2d", {"XPP": "KMAX"}),
        ("asm2d_chemp", {"XPP": "KMAX"}),
        ("asm3_biop", {"XPP": "Kmax_PAO"}),
    ],
)
def test_the_shipped_models_declare_their_storage_maxima(name, limits):
    """The models whose poly-P or glycogen limiter has a maximum declare it on
    PAO (asm2d_chemp through ``extends: asm2d``)."""
    m = aquakin.load_model(name)
    (pao,) = [p for p in m.populations if p.store_limits]
    assert pao.name == "PAO"
    assert dict(pao.store_limits) == limits


def test_a_reactor_steady_state_past_a_store_limit_warns(model):
    """Tanks in series with a long residence time settle at S/X ~ 0.6 in each
    cell: one warning names the furthest cell and counts the other."""
    inlet = np.asarray(model.concentrations({}))
    reactor = TanksInSeries(model, aquakin.SpatialConditions.uniform(T=293.15), 2, 1000.0, inlet=inlet)
    with pytest.warns(StoreLimitWarning, match=r"in cell 1, population P's S/X is 0\.6.* in 1 more place\)"):
        reactor.steady_state()


@pytest.mark.parametrize(
    ("entry", "error"),
    [
        ("{S: fmax, Z: fmax}", "store_limits names 'Z', which is not one of its stores"),
        ("{S: fmaxx}", "gives 'S' the limit 'fmaxx', which is not a model-level parameter"),
        ("{S: -0.5}", "greater than 0"),
    ],
)
def test_a_store_limit_must_name_a_store_and_a_parameter_or_a_positive_number(tmp_path, entry, error):
    """A key that is not one of the population's stores, a value that names no
    model-level parameter, and a number that is not positive are refused at
    load; a positive number is accepted."""
    with pytest.raises(ValueError, match=error):
        _load(tmp_path, MODEL.replace("{S: fmax}", entry))
    numeric = _load(tmp_path, MODEL.replace("{S: fmax}", "{S: 0.25}"))
    assert numeric.populations[0].store_limits == (("S", 0.25),)


def test_a_biofilm_steady_state_past_a_store_limit_warns(model):
    """The same store in a fed biofilm: the warning names a compartment, the
    bulk liquid or a layer, at the furthest ratio."""
    feed = jnp.asarray(model.concentrations({}))
    reactor = aquakin.BiofilmReactor(
        model,
        aquakin.SpatialConditions.uniform(T=293.15),
        n_layers=2,
        thickness=8e-4,
        area_per_volume=50.0,
        diffusivity=1e-4,
        boundary_layer=1e-4,
        feed=feed,
        dilution_rate=1e-3,
    )
    C0 = jnp.broadcast_to(feed, (3, model.n_species))
    with pytest.warns(StoreLimitWarning, match=r"in (the bulk liquid|biofilm layer \d), population P's S/X"):
        reactor.steady_state(C0, model.default_parameters(), warmup=1.0)


def test_one_line_per_store_names_the_furthest_place(model):
    """Two places past the limit give one line, naming the furthest whichever
    comes first; a model without limits, and a traced state, give none."""
    p = model.default_parameters()
    far, near = (model.concentrations({"S": s}) for s in (80.0, 60.0))
    with pytest.warns(StoreLimitWarning) as record:
        warn_past_store_limits("test state", [("cell 0", model, far, p), ("cell 1", model, near, p)])
    (message,) = [str(w.message) for w in record]
    assert "in cell 0, population P's S/X is 0.8" in message
    assert "(and past it in 1 more place)" in message
    asm1 = aquakin.load_model("asm1")
    assert store_limit_excesses(asm1, asm1.concentrations({}), asm1.default_parameters()) == []

    def traced(C):
        warn_past_store_limits("traced state", [("", model, C, p)])
        return C

    _, found = _store_warnings(lambda: jax.jit(traced)(far))
    assert found == []
