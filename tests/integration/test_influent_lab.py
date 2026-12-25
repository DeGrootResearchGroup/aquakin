"""A flowsheet influent given as laboratory measurements (``lab:``, ``fractions:``).

The plant characterizes the measurements when it is built, through
``characterize_lab``, the function ``characterize_influent`` and the assistant's
preview share, and a spec stores the measurements, not the states. Expected
states come from ``fractionate``, the split itself, and from its closed form
where a fraction is changed.
"""

import numpy as np
import pytest

import aquakin
from aquakin.plant.catalog import build_unit
from aquakin.plant.characterize import (
    InfluentFractions,
    characterization_preview,
    characterize_influent,
    characterize_lab,
    fractionate,
)
from aquakin.plant.spec import SpecError, check_spec, load_spec_file, spec_fingerprint

LAB = {"total_cod": 420.0, "tkn": 40.0, "ammonia": 28.0, "alkalinity": 330.0}


def _feed(**settings):
    return {"model": "asm1", "Q": 2000.0, **settings}


def _states(feed, model) -> dict:
    """An influent's concentrations at t = 0, by species."""
    C = feed.at(0.0).C
    return {sp: float(C[i]) for sp, i in model.species_index.items()}


@pytest.fixture
def project_spec(short_study):
    """The one-tank project's flowsheet, read, and the folder it is in."""
    project = short_study.parents[1]
    return load_spec_file(project / "flowsheet.yaml"), project


def test_lab_gives_the_states_fractionate_splits_them_into(asm1):
    got = characterize_lab(asm1, LAB)
    assert got == {k: float(v) for k, v in fractionate(**LAB).items()}
    assert set(got) <= set(asm1.species)


def test_a_fraction_override_moves_cod_between_inert_and_slow_particulates(asm1):
    """XI holds f_xu * total COD, and XB the particulate rest: lowering f_xu by
    0.01 moves 0.01 * total COD from XI to XS, and the nitrogen that COD held
    in XI (``i_XP`` of it) to XND, leaving the other states."""
    base = characterize_lab(asm1, LAB)
    got = characterize_lab(asm1, LAB, {"f_xu": 0.13})
    shift = 0.01 * LAB["total_cod"]
    assert got["XI"] == pytest.approx(base["XI"] - shift, rel=1e-12)
    assert got["XS"] == pytest.approx(base["XS"] + shift, rel=1e-12)
    i_xp = float(asm1.default_parameters()[asm1.param_index["i_XP"]])
    assert got["XND"] == pytest.approx(base["XND"] + i_xp * shift, rel=1e-12)
    assert {k: v for k, v in got.items() if k not in ("XI", "XS", "XND")} == {
        k: v for k, v in base.items() if k not in ("XI", "XS", "XND")
    }


def test_a_flowsheet_influent_is_built_from_its_lab_measurements(asm1):
    feed = build_unit("influent", "feed", _feed(T=288.15, lab=LAB, fractions={"f_xu": 0.13}))
    expected = characterize_influent(
        asm1, flow=2000.0, T=288.15, fractions=InfluentFractions(f_xu=0.13), **LAB
    )
    assert _states(feed, asm1) == _states(expected, asm1)
    assert float(feed.at(0.0).Q) == 2000.0


def test_a_lab_feed_whose_flow_follows_a_pattern_keeps_its_states(asm1):
    feed = build_unit("influent", "feed", _feed(Q="2000 + 500*sin(2*pi*t)", lab=LAB))
    assert _states(feed, asm1) == pytest.approx(
        {sp: characterize_lab(asm1, LAB).get(sp, 0.0) for sp in asm1.species}, rel=1e-12
    )
    assert float(feed.at(0.25).Q) == pytest.approx(2500.0, rel=1e-12)


def test_the_spec_stores_the_measurements_and_rebuilds_the_same_plant(project_spec):
    spec, project = project_spec
    spec["units"]["feed"] = _feed(kind="influent", T=288.15, lab=LAB, fractions={"f_xu": 0.13})
    plant = aquakin.Plant.from_spec(spec, base_dir=project)
    written = plant.to_spec(project / "lab.yaml")["units"]["feed"]
    assert written["lab"] == LAB and written["fractions"] == {"f_xu": 0.13}
    assert written["composition"] == {}
    again = aquakin.Plant.from_spec(project / "lab.yaml")
    assert again.to_spec()["units"]["feed"] == written
    y = plant.initial_state()
    np.testing.assert_array_equal(np.asarray(again.derivative(y)), np.asarray(plant.derivative(y)))


def test_characterize_influent_from_python_is_saved_as_its_measurements(asm1, tmp_path):
    plant = aquakin.Plant("lab", time_unit="d")
    plant.add_unit(
        aquakin.CSTRUnit(
            "tank", asm1, volume=1000.0, input_port_names=["in"], conditions={"T": 293.15}
        )
    )
    feed = characterize_influent(
        asm1, flow=2000.0, fractions=InfluentFractions(f_snh=0.75), total_cod=420.0, tkn=40.0
    )
    plant.add_influent("feed", feed, to="tank.in")
    written = plant.to_spec(tmp_path / "flowsheet.yaml")["units"]["feed"]
    assert written["lab"] == {"total_cod": 420.0, "tkn": 40.0}
    assert written["fractions"] == {"f_snh": 0.75}
    rebuilt = aquakin.Plant.from_spec(tmp_path / "flowsheet.yaml")
    assert _states(rebuilt.influents["feed"], asm1) == _states(feed, asm1)


def test_lab_measurements_enter_the_fingerprint_and_a_plain_feed_keeps_its_own(project_spec):
    spec, _ = project_spec
    plain = spec_fingerprint(spec)
    spec["units"]["feed"] = {**spec["units"]["feed"], "lab": None, "fractions": None}
    assert spec_fingerprint(spec) == plain  # unset, they are not there
    spec["units"]["feed"] = _feed(kind="influent", lab=LAB)
    one = spec_fingerprint(spec)
    spec["units"]["feed"]["lab"] = {**LAB, "tkn": 41.0}
    assert spec_fingerprint(spec) not in (one, plain)


@pytest.mark.parametrize(
    "settings, message",
    [
        (
            _feed(lab={**LAB, "total_COD": 1.0}),
            "lab: 'total_COD' is not a measurement. Did you mean: total_cod?",
        ),
        (_feed(lab={"total_cod": 420.0}), "lab: needs total_cod and tkn; tkn is missing"),
        (
            _feed(lab=LAB, fractions={"fxu": 0.1}),
            "fractions: 'fxu' is not a fraction. Did you mean: f_xu",
        ),
        (_feed(fractions={"f_xu": 0.1}), "fractions apply to its lab measurements; set lab"),
        (_feed(lab=LAB, composition={"SNH": 1.0}), "set neither composition nor series with lab"),
        (
            {"model": "asm1", "series": "feed.csv", "lab": LAB},
            "set neither composition nor series with lab",
        ),
        (
            _feed(lab=LAB, units={"Q": "m3/h", "SNH": "mg/L"}),
            "units may name only t, Q and T, not SNH",
        ),
        (_feed(lab={**LAB, "ammonia": 50.0}), "ammonia exceeds tkn"),
    ],
)
def test_a_lab_influent_that_cannot_be_characterized_is_refused(settings, message):
    with pytest.raises(ValueError) as refused:
        build_unit("influent", "feed", settings)
    assert message in str(refused.value)


def test_a_model_without_the_asm1_states_is_refused(asm2d):
    with pytest.raises(ValueError, match="characterizing an influent needs the ASM1 state"):
        build_unit("influent", "feed", _feed(model="asm2d", lab=LAB), models={"asm2d": asm2d})


def test_a_refused_lab_influent_is_named_in_the_flowsheet_check(project_spec):
    spec, project = project_spec
    spec["units"]["feed"] = _feed(kind="influent", lab={"total_cod": 420.0})
    report = check_spec(spec, base_dir=project)
    assert not report["ok"]
    assert "lab: needs total_cod and tkn; tkn is missing" in str(report)


def test_a_lab_value_that_is_no_number_is_refused_when_the_spec_is_read(project_spec):
    spec, project = project_spec
    spec["units"]["feed"] = _feed(kind="influent", lab={**LAB, "tkn": "forty"})
    with pytest.raises(SpecError, match=r"units\.feed: .*lab"):
        spec_fingerprint(spec)


def test_the_preview_gives_each_state_with_its_unit_and_every_fraction(asm1):
    got = characterization_preview(asm1, LAB, {"f_xu": 0.13})
    states = characterize_lab(asm1, LAB, {"f_xu": 0.13})
    assert got["model"] == "asm1" and got["warnings"] == []
    assert got["states"] == {
        k: {"value": v, "unit": asm1.species_units.get(k, "")} for k, v in states.items()
    }
    assert got["states"]["SNH"] == {"value": 28.0, "unit": asm1.species_units["SNH"]}
    assert got["measured"]["alkalinity"] == {"value": 330.0, "unit": "mg CaCO3/L"}
    assert got["fractions"]["f_xu"] == 0.13
    assert got["fractions"]["f_snh"] == InfluentFractions().f_snh


def test_the_preview_returns_a_cod_split_that_does_not_close_as_a_warning(asm1):
    # More soluble inert COD than soluble COD leaves the soluble biodegradable
    # fraction negative; clamped to zero, the states hold more COD than measured.
    lab = {**LAB, "flocculated_filtered_cod": 85.0, "soluble_inert_cod": 100.0}
    got = characterization_preview(asm1, lab)
    assert len(got["warnings"]) == 1
    assert got["warnings"][0].startswith("Influent COD fractionation does not close")


def test_the_preview_lists_the_fractions_the_split_used(tmp_path):
    """A model's own nitrogen contents close the TKN balance, so they are what
    the preview lists: it gave the defaults (0.086 and 0.06), which do not give
    the XND beside them."""
    path = tmp_path / "less_nitrogen.yaml"
    path.write_text("model: {name: less_nitrogen, extends: asm1}\n"
                    "parameters: {i_XB: {value: 0.05}, i_XP: {value: 0.02}}\n")
    model = aquakin.load_model_from_file(path)
    got = characterization_preview(model, LAB)
    assert got["fractions"]["iN_xb"] == 0.05 and got["fractions"]["iN_xi"] == 0.02
    again = fractionate(**LAB, fractions=InfluentFractions(**got["fractions"]))
    assert again["XND"] == pytest.approx(got["states"]["XND"]["value"], rel=1e-12)
    named = characterization_preview(model, LAB, {"iN_xb": 0.07})
    assert named["fractions"]["iN_xb"] == 0.07
