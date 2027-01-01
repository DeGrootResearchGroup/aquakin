"""What a stream or a tank holds, read in fixed units whatever its model's.

:func:`aquakin.plant.readings.reading` is the one definition of the reported TSS,
COD, BOD, TKN, NOx, TN and TP. The effluent metrics, the sludge figures and the
evaluation used to take raw concentrations, and each caller had to convert them
first: some did not (#1988), and streams were read with another tank's model
(#1915).
"""

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import CSTRUnit, IdealClarifier, IFASUnit, MBRUnit, Plant
from aquakin.plant.bsm.evaluation import _bypass_bod_correction
from aquakin.plant.design import sludge_metrics
from aquakin.plant.measures import measure_map
from aquakin.plant.metrics import derived_TKN, effluent_averages, effluent_quality_index
from aquakin.plant.readings import (
    READING_UNITS,
    reading,
    reading_weights,
    shared_parameters,
)
from aquakin.plant.streams import StreamSeries
from aquakin.plant.translators import UnitScalingTranslator
from aquakin.schema.loader import shipped_model_data, shipped_model_names
from tests.helpers import held_solution
from tests.model_variants import compiled, with_amounts_in_smaller_units

RTOL = 1e-12


@pytest.fixture(scope="module")
def in_mg_cod(asm1):
    """``asm1`` with its COD states, and the contents per COD, in mg."""
    return compiled(with_amounts_in_smaller_units(shipped_model_data("asm1"), "COD"))


def _same_water(model, of):
    """The default state of ``of``, in ``model``'s units."""
    factors = [
        aquakin.conversion_factor(of.species_units[s], model.species_units[s]) for s in of.species
    ]
    return of.default_concentrations() * jnp.asarray(factors)


def _stream(model, of, clock="d"):
    C = _same_water(model, of)
    return StreamSeries(t=jnp.array([0.0, 1.0]), Q=jnp.array([1000.0, 1000.0]),
                        C=jnp.stack([C, C]), model=model, _flow_time_unit=clock)


# --- #1988: the benchmark metrics of a model in other units -------------------


@pytest.mark.parametrize("name, right", [
    ("COD", 965.0), ("BOD", 203.0), ("TSS", 656.25), ("TKN", 72.1), ("SNH", 10.0), ("SNO", 5.0),
])
def test_effluent_averages_are_in_grams_whatever_the_model(asm1, in_mg_cod, name, right):
    """By hand from the default state: the COD is the sum 30 + 60 + 25 + 200 + 500 +
    100 + 50 of its seven COD states, and the TKN 10 + 1 + 5 + 0.086 * 600 + 0.06 * 75."""
    for model in (asm1, in_mg_cod):
        assert effluent_averages(_stream(model, asm1))[name] == pytest.approx(right, rel=RTOL)


def test_the_effluent_quality_index_does_not_depend_on_the_units(asm1, in_mg_cod):
    """1000 m3/d of (2 TSS + COD + 2 BOD + 30 TKN + 10 SNO) g/m3."""
    right = 2 * 656.25 + 965.0 + 2 * 203.0 + 30 * 72.1 + 10 * 5.0
    for model in (asm1, in_mg_cod):
        assert effluent_quality_index(_stream(model, asm1)) == pytest.approx(right, rel=RTOL)


def test_the_effluent_quality_index_is_per_day_on_the_clock_of_the_stream(asm1):
    """It read an hourly plant's flow as per day unless told, 24 times too little."""
    per_day = effluent_quality_index(_stream(asm1, asm1))
    hourly = _stream(asm1, asm1, clock="h")  # the same number of m3, each hour
    assert effluent_quality_index(hourly) == pytest.approx(24 * per_day, rel=RTOL)
    assert effluent_quality_index(hourly, time_unit="h") == pytest.approx(24 * per_day, rel=RTOL)
    # The flow's clock counts, not the unit its times were asked for in.
    asked = _tank_plant_eqi(asm1)
    assert asked["h"] == pytest.approx(asked["d"], rel=1e-9)


def _tank_plant_eqi(asm1):
    """The EQI of one hourly tank's outlet, its solve asked for in days and in hours."""
    plant = _plant(asm1, asm1, asm1, asm1, clock="h")
    span = {"h": 24.0, "d": 1.0}
    return {
        unit: effluent_quality_index(plant.stream(
            plant.solve((0.0, end), t_eval=np.linspace(0.0, end, 5), time_unit=unit), "r1.out"
        ))
        for unit, end in span.items()
    }


def test_derived_tkn_reads_a_content_in_the_unit_it_declares(asm1, in_mg_cod):
    """``i_XB`` is 8.6e-5 g N per mg COD there; given by the caller, it is per g."""
    C = _same_water(in_mg_cod, asm1)
    assert float(derived_TKN(C, in_mg_cod)) == pytest.approx(72.1, rel=RTOL)
    given = dict(i_XB=0.08, i_XP=0.05)
    right = float(derived_TKN(asm1.default_concentrations(), asm1, **given))
    assert float(derived_TKN(C, in_mg_cod, **given)) == pytest.approx(right, rel=RTOL)
    assert right != pytest.approx(72.1, rel=1e-2)


def test_the_bypassed_bod_does_not_depend_on_the_units(asm1, in_mg_cod):
    """The biodegradable COD is 812 g/m3, so 500 m3/d bypassed adds to the EQI
    2 * (0.65 - 0.25) * 812 * 500 / 1000 = 324.8."""
    for model in (asm1, in_mg_cod):
        s = _stream(model, asm1)
        eqi, bod = _bypass_bod_correction(s.t, 100.0, s.Q, s.C, 0.5 * s.Q, s.C, model, 0.08)
        assert eqi == pytest.approx(424.8, rel=RTOL)
        assert bod == pytest.approx(812 * (0.25 * 2 + 0.65) / 3, rel=RTOL)


# --- one definition ------------------------------------------------------------


@pytest.mark.parametrize("name", shipped_model_names())
def test_a_reading_is_the_measured_channel(name):
    """TKN and the other contents had a second definition beside the channel's."""
    model = aquakin.load_model(name)
    C = np.random.default_rng(0).uniform(1.0, 100.0, (3, model.n_species))
    for what in ("COD", "TKN", "NOx", "TN", "TP"):
        try:
            channel = measure_map(model, [what]).W[:, 0]
        except KeyError:
            if what != "COD":  # a model without a composition gives its COD by its units
                with pytest.raises(KeyError, match=name):  # says which model
                    reading(C, model, what)
            continue
        np.testing.assert_allclose(reading(C, model, what), C @ channel, rtol=1e-13)


def test_a_model_named_like_asm1_without_a_composition_is_read_by_its_names(tmp_path):
    """Its own ``i_XB`` counts; ``i_XP``, which it lacks, is the standard 0.06."""
    names = ["SNH", "SND", "XND", "XB_H", "XB_A", "XP", "XI"]
    species = "\n".join(
        f'  - {{name: {s}, default_concentration: 1.0, units: "g/m3", description: x}}' for s in names
    )
    path = tmp_path / "named.yaml"
    path.write_text(f"""model: {{name: named, version: "1.0", description: x}}
species:
{species}
parameters:
  i_XB: {{value: 0.05, units: "-"}}
reactions:
  - name: decay
    description: x
    rate: "k * [XB_H] * i_XB"
    stoichiometry: {{XB_H: -1.0, XP: 1.0}}
    parameters: {{k: {{value: 1.0, units: "1/d"}}}}
""")
    model = aquakin.load_model_from_file(path)
    ones = np.ones(model.n_species)
    assert float(reading(ones, model, "TKN")) == pytest.approx(3 + 2 * 0.05 + 2 * 0.06)
    doubled = model.parameter_values({"i_XB": 0.10})
    assert float(reading(ones, model, "TKN", params=doubled)) == pytest.approx(3 + 0.2 + 0.12)


def test_what_is_no_reading_or_is_not_there_is_refused(asm1):
    C = asm1.default_concentrations()
    with pytest.raises(KeyError, match="'SNH' is not a reading; one of"):
        reading(C, asm1, "SNH")
    with pytest.raises(KeyError, match="carries nothing measured as TP"):
        reading(C, asm1, "TP")


def test_a_name_shared_with_asm1_is_not_taken_for_it():
    """``asmn_n2o``'s SNO is nitric oxide: an EQI that read it as nitrate would
    be a number, and wrong."""
    model = aquakin.load_model("asmn_n2o")
    s = _stream(model, model)
    for metric in (effluent_quality_index, effluent_averages):
        with pytest.raises(KeyError, match=r"defined on ASM1's nitrogen species.*'XB_A'"):
            metric(s)
    with pytest.raises(KeyError, match=r"stream\.reading\('TKN'\) reads any model"):
        derived_TKN(s)
    assert np.all(s.reading("TKN") > 0.0)


# --- a stream's readings and loads ----------------------------------------------


@pytest.mark.parametrize("name", [n for n in READING_UNITS if n != "TP"])
def test_a_stream_reads_and_carries_the_same_in_any_units(asm1, in_mg_cod, name):
    per_day, per_hour = _stream(asm1, asm1), _stream(in_mg_cod, asm1, clock="h")
    right = np.asarray(per_day.reading(name))
    np.testing.assert_allclose(per_hour.reading(name), right, rtol=RTOL)
    # 1000 m3 of g/m3 is the same number of kg.
    np.testing.assert_allclose(per_day.load(name), right, rtol=RTOL)
    np.testing.assert_allclose(per_hour.load(name), 24 * right, rtol=RTOL)


def test_a_reading_follows_the_parameters_given(asm1):
    s = _stream(asm1, asm1)
    params = asm1.parameter_values({"i_XB": 0.0, "i_XP": 0.0})
    np.testing.assert_allclose(s.reading("TKN", params=params), 16.0, rtol=RTOL)
    np.testing.assert_allclose(s.load("TKN", params=params), 16.0, rtol=RTOL)


def test_a_load_needs_the_clock_of_the_flow(asm1):
    s = StreamSeries(t=jnp.zeros(1), Q=jnp.ones(1), C=asm1.default_concentrations()[None], model=asm1)
    with pytest.raises(ValueError, match="the TSS load needs the time unit"):
        s.load("TSS")


# --- #1915: streams and tanks of other units in one plant -------------------------


def _plant(tank, settler, feed, asm1, clock="d", translator=None):
    plant = Plant("mixed", time_unit=clock)
    plant.add_unit(CSTRUnit("r1", tank, volume=100.0, input_port_names=["inlet"],
                            conditions={c: {"T": 293.15, "pH": 7.0}[c] for c in tank.conditions_required}))
    plant.add_unit(IdealClarifier(
        "clar", model=settler, underflow_Q=10.0, capture_efficiency=0.5,
        particulate_species=[s for s in settler.species if s.startswith("X")],
    ))
    plant.connect("r1.out", "clar.inlet")
    water = dict(zip(feed.species, map(float, _same_water(feed, asm1)), strict=True))
    plant.add_influent("feed", feed.influent(water, Q=20.0), to="r1", translator=translator)
    plant.register_stream("wastage", "clar.underflow")
    plant.register_stream("effluent", "clar.overflow")
    return plant


@pytest.mark.parametrize("other", ["settler", "feed"])
@pytest.mark.parametrize("substrate", ["BOD", "COD"])
def test_sludge_figures_read_each_stream_with_its_own_model(asm1, in_mg_cod, other, substrate):
    """Every stream was read with the first reactor's model, so a settler or a
    feed in other units gave an SRT or an F:M a thousand times off."""
    plain = dict.fromkeys(("tank", "settler", "feed"), asm1)
    figures = []
    for models in (plain, plain | {other: in_mg_cod}):
        plant = _plant(**models, asm1=asm1)
        m = sludge_metrics(plant, held_solution(plant, 2), effluent_port="clar.overflow",
                           waste_port="clar.underflow", substrate=substrate)
        figures.append([m.SRT, m.FM, m.solids_wasted, m.solids_effluent, m.influent_bod_load, m.mlss])
    np.testing.assert_allclose(figures[1], figures[0], rtol=1e-9)


def _changed(asm1):
    """``asm1``'s parameters of a run that changed two of them."""
    params = np.array(asm1.default_parameters())
    params[asm1.param_index["f_P"]] = 0.3
    params[asm1.param_index["i_XB"]] = 0.05
    return params


@pytest.mark.parametrize("other", ["in_mg", "asm1_ammonia_limitation"])
def test_a_feed_of_another_model_is_read_at_the_parameters_of_the_run(asm1, in_mg_cod, other):
    """It was read at its own defaults, so a changed ``f_P`` was dropped."""
    feed = in_mg_cod if other == "in_mg" else aquakin.load_model(other)
    translator = None if other == "in_mg" else UnitScalingTranslator(feed, asm1)
    loads = []
    for model in (asm1, feed):
        plant = _plant(asm1, asm1, model, asm1, translator=translator if model is feed else None)
        params = plant.default_parameters().at[plant.parameter_index("asm1.f_P")].set(0.3)
        solution = held_solution(plant, 2)
        solution = dataclasses.replace(solution, params=params)
        loads.append(sludge_metrics(plant, solution, params, effluent_port="clar.overflow",
                                    waste_port="clar.underflow").influent_bod_load)
    C = asm1.default_concentrations()
    at = {s: float(C[asm1.species_index[s]]) for s in ("SS", "XS", "XB_H", "XB_A")}
    right = 20.0 * 0.65 * (at["SS"] + at["XS"] + 0.7 * (at["XB_H"] + at["XB_A"])) * 1e-3
    assert loads == pytest.approx([right, right], rel=1e-9)


def test_shared_parameters_are_converted_and_others_keep_their_default(asm1, in_mg_cod):
    params = _changed(asm1)
    shared = shared_parameters(in_mg_cod, asm1, params)
    at = in_mg_cod.param_index
    assert shared[at["f_P"]] == 0.3 and shared[at["i_XB"]] == pytest.approx(0.05e-3)
    np.testing.assert_allclose(shared_parameters(in_mg_cod, asm1, asm1.default_parameters()),
                               in_mg_cod.default_parameters(), rtol=1e-12)
    asm3 = aquakin.load_model("asm3")
    alone = [i for name, i in asm3.param_index.items() if name not in asm1.param_index]
    kept = shared_parameters(asm3, asm1, params)
    np.testing.assert_array_equal(kept[alone], np.asarray(asm3.default_parameters())[alone])
    assert shared_parameters(asm1, asm1, params) is params


def test_a_parameter_of_another_quantity_or_without_a_unit_is_not_shared(asm1):
    for unit in ("1/d", ""):
        other = dataclasses.replace(
            asm1, parameter_units={**asm1.parameter_units, "f_P": unit})
        shared = shared_parameters(other, asm1, _changed(asm1))
        assert shared[other.param_index["f_P"]] == asm1.default_parameters()[asm1.param_index["f_P"]]


@pytest.mark.parametrize("name", ["asm3", "asm2d"])
def test_tanks_of_two_models_are_each_weighed_by_their_own(asm1, name):
    """The second tank's state was read by the first one's columns: a wrong sludge
    age, or a shape error where the models have different numbers of species."""
    second = aquakin.load_model(name)
    plant = _plant(asm1, asm1, asm1, asm1)
    plant.add_unit(CSTRUnit("r2", second, volume=50.0, input_port_names=["inlet"],
                            conditions={c: {"T": 293.15, "pH": 7.0}[c] for c in second.conditions_required}))
    plant.add_influent("side", second.influent({}, Q=1.0), to="r2.inlet")
    solution = held_solution(plant, 2)
    m = sludge_metrics(plant, solution, influent_name="feed", effluent_port="clar.overflow",
                       waste_port="clar.underflow", substrate="COD", reactor_units=["r1", "r2"])
    solids = [float(reading(solution.unit_state(unit)[0], model, "TSS")) * volume
              for unit, model, volume in (("r1", asm1, 100.0), ("r2", second, 50.0))]
    assert solids[0] == pytest.approx(65625.0)  # 0.75 * 875 g COD/m3 in 100 m3
    assert m.mlss == pytest.approx(sum(solids) / 150.0)
    lost = (m.solids_wasted + m.solids_effluent) * 1e3
    assert pytest.approx(sum(solids) / lost, rel=1e-9) == m.SRT


def _film_tank(model):
    return IFASUnit("r2", model, volume=50.0, input_port_names=["inlet"], n_layers=3,
                    specific_surface_area=500.0, fill_fraction=0.4, biofilm_thickness=5e-4,
                    conditions={"T": 293.15})


def _membrane_tank(model):
    return MBRUnit("r2", model, volume=50.0, input_port="inlet", waste_flow=1.0,
                   particulate_species=[s for s in model.species if s.startswith("X")],
                   membrane_area=500.0, conditions={"T": 293.15})


@pytest.mark.parametrize("tank", [_film_tank, _membrane_tank])
def test_a_tank_with_more_state_than_its_liquid_is_weighed_in_any_units(asm1, in_mg_cod, tank):
    """In mg the film's layers, or the membrane's fouling, reached the solids
    reading with the liquid, and it raised a shape error."""
    mlss = []
    for model in (asm1, in_mg_cod):
        plant = _plant(asm1, asm1, asm1, asm1)
        plant.add_unit(tank(model))
        plant.add_influent("side", model.influent({}, Q=5.0), to="r2.inlet")
        m = sludge_metrics(plant, held_solution(plant, 2), influent_name="feed",
                           effluent_port="clar.overflow", waste_port="clar.underflow",
                           substrate="COD", reactor_units=["r1", "r2"])
        mlss.append(m.mlss)
    assert mlss == pytest.approx([656.25, 656.25])  # 0.75 * 875 g COD/m3 in both tanks


@pytest.mark.parametrize("name", ["asmn_n2o", "asm2d_tud"])
def test_evaluate_notes_an_index_the_model_has_no_states_for(name):
    """It raised a ``KeyError`` for a species of ASM1's (of ``asmn_n2o``'s,
    ``SNH`` and ``SNO`` are there)."""
    model = aquakin.load_model(name)
    plant = _plant(model, model, model, model)
    ev = plant.evaluate(held_solution(plant, 2), settings=aquakin.plant.EvaluationSettings(indices=True))
    assert "EQI" not in ev.indices
    assert any(f"EQI: it is defined on ASM1's states, which '{name}' lacks" in n for n in ev.notes)


def test_the_biodegradable_weights_of_a_model_with_two_scales(asm1, in_mg_cod):
    """The inert share a decay leaves is a ratio of masses, not of numbers."""
    right = reading_weights(asm1, "BODu")
    scale = np.asarray(_same_water(in_mg_cod, asm1)) / np.asarray(asm1.default_concentrations())
    np.testing.assert_allclose(reading_weights(in_mg_cod, "BODu") * scale, right, rtol=1e-12)
