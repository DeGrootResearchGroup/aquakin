"""The inputs and rules of the bio-P level's full-scale cases
(``tests/validation/plantwide_full_scale.py``), checked without running a plant.

The papers' rate constants, converted to the level's units, give the 1999 rate
laws' numbers; the influents carry the measured totals; and the acceptance
rules classify and judge as they are written.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.plantwide_states import conditions, state_vector
from tests.validation import holten_plant
from tests.validation import plantwide_full_scale as fs
from tests.validation import plantwide_full_scale_results as results
from tests.validation.full_scale_diagnosis import level_without_organic_n_and_p


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    folder = tmp_path_factory.mktemp("organic_p")
    return {p: fs.model_with_organic_p(p, folder) for p in (fs.OWN_ORGANIC_P, fs.ORGANIC_P_CONTENT)}


@pytest.mark.parametrize("t_c", [12.0, 17.6])
def test_the_published_rate_constants_give_the_1999_rates(models, t_c):
    """van Veldhuizen et al. (1999), Table 2, with every switch near 1: PHA use
    ``k_PHA f_PHA^(2/3) X``, glycogen ``k_GLY f_PHA^(2/3) / f_GLY X``, poly-P
    ``k_PP / f_PP X`` and acetate uptake ``q X`` (g COD or g P per day), times
    exp(0.069 (T - 20)). The level's storage maxima and its PHA switch at 0.01
    are divided out, and the state is one where its limit on storage (no more than
    the PHA oxidized can pay for) is not reached. The switches left are within
    1e-3 of 1."""
    model = models[fs.OWN_ORGANIC_P]
    p = model.default_parameters()
    for name, value in fs.published_values("Hardenberg", 7.0).items():
        p = p.at[model.param_index[name]].set(value)
    x, pha, gly, pp = 1000.0, 200.0, 220.0, 100.0
    state = dict(SO2=1e9, SNH4=1e9, SPO4=1e9, XPAO=x, XPHA_PAO_AC=pha, XGLY_PAO=gly, XPP=pp)
    factor = np.exp(0.069 * (t_c - 20.0))

    def rates(values):
        r = model.rates(state_vector(model, values), p, conditions(273.15 + t_c, 7.0), 0)
        return dict(zip(model.reaction_names, np.asarray(r), strict=True))

    r = rates(state)
    f_pha, f_gly, f_pp = pha / x, gly / x, pp / x
    mol = fs.COD_X
    f_pha_mol, f_gly_mol, f_pp_mol = f_pha * mol / 36.0, f_gly * mol / 32.0, f_pp * mol / 31.0
    pha_switch = f_pha_mol / (0.01 + f_pha_mol)
    room = {k: m - f for k, m, f in (("GLY", 0.27, f_gly_mol), ("PP", 0.30, f_pp_mol))}
    room = {k: v / (0.01 + v) for k, v in room.items()}
    expected = {
        "PAO_aerobic_growth_on_PHA_AC": 7.55 * f_pha ** (2 / 3) * x * factor * pha_switch,
        "PAO_aerobic_glycogen_storage_AC": 1.09 * f_pha ** (2 / 3) / f_gly * x * factor * room["GLY"],
        "PAO_aerobic_polyP_storage_AC": 0.05 / f_pp * x * factor * room["PP"],
    }
    for name, value in expected.items():
        assert r[name] == pytest.approx(value, rel=5e-3), name
    fed = rates(dict(SA=1e9, XPAO=x, XGLY_PAO=gly, XPP=pp))
    assert fed["PAO_uptake_of_acetate"] == pytest.approx(9.67 * x * factor, rel=5e-3)
    released = fed["PAO_uptake_of_acetate"] * 0.25 * 31 / 32 + fed["PAO_uptake_of_acetate_transport_energy"] * 31 / 32
    assert released / fed["PAO_uptake_of_acetate"] == pytest.approx(0.36, rel=1e-6)


def test_the_influents_carry_the_measured_totals(models):
    """Hardenberg: 8.4 g P/m3 in total and 91 g COD/m3 of VFA (Table 2). Holten:
    TKN 51 and total P 7.3 (Table 5) at both organic P contents."""

    def total(model, feed, quantity):
        contents = model.composition()
        return sum(float(contents[s].get(quantity, 0.0)) * v for s, v in feed.items())

    influent, _ = fs.hardenberg_feeds(fs.HARDENBERG_MAIN)
    assert total(models[fs.ORGANIC_P_CONTENT], influent, "P") == pytest.approx(8.4, abs=2e-3)
    assert influent["SA"] + influent["SPRO"] == pytest.approx(91.0)
    assert influent["SPRO"] / 91.0 == pytest.approx((12.3 + 5.2 / 2) / (68.3 + 12.3 + 5.4 + 5.2), abs=5e-3)
    for content, model in models.items():
        feed = fs.holten_feed(model, fs.replace(fs.HOLTEN_MAIN, organic_p=content))
        assert total(model, feed, "P") == pytest.approx(holten_plant.INFLUENT_TP, abs=2e-3)
        assert total(model, feed, "N") == pytest.approx(holten_plant.INFLUENT_TKN, abs=5e-3)


def test_every_published_constant_is_mapped_or_explained():
    """Each parameter ``published_values`` sets is in ``PUBLISHED``, and the
    reverse."""
    mapped = {name for entry in fs.PUBLISHED for name in entry.ours}
    for plant in ("Hardenberg", "Holten"):
        assert set(fs.published_values(plant, 7.0)) == mapped
    assert all(entry.why for entry in fs.PUBLISHED)


def test_a_quantity_passes_only_inside_its_band_in_every_case():
    assert fs.classify([1.0, 2.0], 1.0, 2.0) == "pass"
    assert fs.classify([0.5, 2.5], 1.0, 2.0) == "miss"
    assert fs.classify([1.5, 2.5], 1.0, 2.0) == "depends on the input"


@pytest.mark.parametrize(("plant", "needed"), [("Hardenberg", 6), ("Holten", 5)])
def test_the_verdict_needs_two_thirds_the_nitrate_and_both_phosphorus_conditions(plant, needed):
    bands = fs.BANDS[plant]
    required = {fs.NITRATE[plant], fs.ANAEROBIC_P[plant]}
    others = [k for k in bands if k not in required]
    inside = {k: 0.5 * (low + high) for k, (low, high) in bands.items()}

    def result(missed, final_p=0.0):
        return [{**inside, **dict.fromkeys(missed, 1e6), fs.FINAL_P[plant]: final_p}]

    allowed = len(bands) - needed
    assert fs.verdict(plant, result(others[:allowed]))[0]
    assert not fs.verdict(plant, result(others[: allowed + 1]))[0]
    for key in required:
        assert not fs.verdict(plant, result([key]))[0]
    limit = fs.FINAL_P_MAX[plant]
    assert fs.verdict(plant, result([], limit))[0]
    assert not fs.verdict(plant, result([], limit + 1e-6))[0]
    # One range end outside its band is enough to lose a required quantity.
    assert not fs.verdict(plant, result([]) + result([fs.NITRATE[plant]]))[0]


@pytest.mark.parametrize(
    ("plant_name", "case"),
    [
        ("Hardenberg", fs.replace(fs.HARDENBERG_MAIN, ph=7.5, temperature_c=20.0)),
        ("Holten", fs.replace(fs.HOLTEN_MAIN, ph=6.8, temperature_c=10.0)),
    ],
)
def test_the_plants_take_the_case_and_name_every_counted_quantity(models, plant_name, case):
    """Every tank is at the case's pH and temperature, the aerated ones strip
    the level's gases, and ``quantities`` reads each counted quantity from the
    plant's streams (here at a start state: no plant is solved)."""
    model = models[case.organic_p]
    plant, params = fs.build(plant_name, model, case)
    values = {n: float(params[plant.parameter_index(n)]) for n in plant.parameter_names()}
    for tank in plant.activated_sludge_reactors():
        assert values[f"{tank}.T"] == pytest.approx(273.15 + case.temperature_c)
        assert plant.units[tank].conditions["pH"] == case.ph
    aerated = [u for u in plant.units.values() if getattr(u, "aeration", None) is not None]
    assert aerated
    assert all(u.aeration.stripped == "model" for u in aerated)
    y0 = fs.start_state(plant, model, "nitrifying")
    read = fs.quantities(plant_name, model, plant.outputs_at(0.0, y0, params))
    needed = {*fs.BANDS[plant_name], fs.FINAL_P[plant_name], fs.NITRATE[plant_name]}
    assert needed <= set(read)
    assert all(np.isfinite(v) for v in read.values())


def test_distinct_states_and_stability_are_judged_as_written():
    base = {"a": 10.0, "b": 0.001}
    assert fs.distinct([base, {"a": 10.05, "b": 0.009}, {"a": 11.0, "b": 0.001}]) == [0, 2]
    assert fs.is_stable({"XGAOC": (-0.01, 3.0), "XGAOA": (1e-6, 1.001)})
    assert not fs.is_stable({"XGAOC": (-0.01, 1.0), "XGAOA": (1e-3, 1.2)})


def test_the_corrected_holten_influents_change_no_class():
    """On the influents added after the fault in it was found, no counted quantity
    is in its band either, with the level's constants or the papers'."""
    for influent, runs in results.CORRECTED_HOLTEN.items():
        for run in runs:
            described, classes = fs.verdict("Holten", [results.corrected(influent, run)])
            assert not described
            assert {classes[key] for key in fs.BANDS["Holten"]} == {"miss"}, (influent, run)


def test_the_inert_nitrogen_changes_no_holten_class_on_the_authors_influent():
    """Nor at the raised N content of the inert solids."""
    assert set(results.RERUN_AUTHORS_SIMULATION) == set(results.CORRECTED_HOLTEN[holten_plant.AUTHORS_SIMULATION])
    for run in results.RERUN_AUTHORS_SIMULATION:
        described, classes = fs.verdict("Holten", [results.rerun_on_the_authors_influent(run)])
        assert not described
        assert {classes[key] for key in fs.BANDS["Holten"]} == {"miss"}, run


def test_the_corrected_influents_carry_what_they_say(models, tmp_path):
    """The measured totals (TKN 51, total P 7.3) with nothing in the organics, and
    the same as ammonium and phosphate with the organics' N and P on top, at the
    level's own contents (64.93 g N/m3 when its inert solids held 0.02 g N/g COD)."""

    def totals(model):
        feed = {**fs.holten_feed(model, fs.HOLTEN_MAIN), "SNH4": holten_plant.INFLUENT_TKN, "SPO4": holten_plant.INFLUENT_TP}
        contents = model.composition()
        return [sum(float(contents[s].get(q, 0.0)) * v for s, v in feed.items()) for q in ("N", "P")]

    assert totals(level_without_organic_n_and_p(tmp_path)) == pytest.approx([51.0, 7.3], abs=5e-3)
    assert totals(models[fs.OWN_ORGANIC_P]) == pytest.approx([66.65, 11.51], abs=0.01)


@pytest.mark.parametrize("record", ["RECORDED", "RERUN_INERT_N"])
@pytest.mark.parametrize(
    ("plant_name", "passes", "misses", "final_p"),
    [("Hardenberg", 3, 3, "depends on the input"), ("Holten", 0, 7, "pass")],
)
def test_the_recorded_runs_describe_neither_plant(plant_name, passes, misses, final_p, record):
    """The verdict of the recorded runs: every start of the main case and every
    range end is recorded, and neither plant is described. The post hoc rerun at the
    raised N content of the inert solids counts the same."""
    record = getattr(results, record)
    runs = set(record[plant_name]) - {results.PUBLISHED_RUN}
    ends = set(fs.CASES[plant_name]) - {"main"}
    assert runs == ends | {f"main, {start}" for start in fs.STARTS}
    described, classes = fs.verdict(plant_name, results.judged(plant_name, record))
    assert not described
    counted = [classes[key] for key in fs.BANDS[plant_name]]
    assert (counted.count("pass"), counted.count("miss")) == (passes, misses)
    assert classes[fs.FINAL_P[plant_name]] == final_p
    assert classes[fs.NITRATE[plant_name]] == "miss"
