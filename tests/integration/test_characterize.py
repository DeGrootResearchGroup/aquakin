"""Influent characterization + CSV column_map (issue #136).

``fractionate`` / ``characterize_influent`` map influent aggregate measurements
(total COD, TKN, ammonia, alkalinity, optional filtered/flocculated COD) to the
ASM1 state vector, following the SUMO Sumo1 raw-influent fractionation reduced to
ASM1; ``read_influent_csv(column_map=...)`` does it per row for an
arbitrary-header CSV. Checks the SUMO worked example, COD/TKN conservation, the
fractions-only and array paths, and the column_map loader.
"""
import ast
import dataclasses
import re

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import (
    InfluentFractions,
    characterize_influent,
    fractionate,
)
from aquakin.plant.characterize import characterize_lab, in_model_units
from aquakin.plant.influent import _influent_from_column_map
from aquakin.plant.metrics import derived_TKN

_COD_STATES = ("SI", "SS", "XI", "XS", "XB_H", "XB_A", "XP")


# --- fractionate against the SUMO Sumo1 raw-influent worked example ----------

def test_fractionate_matches_sumo_example():
    # the spreadsheet's example: TCOD 420, filtered 170, flocculated 85,
    # soluble-inert 20, TKN 34.4, ammonia 24, alkalinity 330.
    s = fractionate(total_cod=420.0, tkn=34.4, ammonia=24.0, alkalinity=330.0,
                    filtered_cod=170.0, flocculated_filtered_cod=85.0,
                    soluble_inert_cod=20.0)
    assert s["SI"] == pytest.approx(20.0)
    assert s["SS"] == pytest.approx(65.0)
    assert s["XI"] == pytest.approx(75.8)
    assert s["XS"] == pytest.approx(234.0)
    assert s["XB_H"] == pytest.approx(21.0)
    assert s["XP"] == pytest.approx(4.2)
    assert s["XB_A"] == 0.0 and s["SO"] == 0.0
    assert s["SNH"] == pytest.approx(24.0)
    assert s["SALK"] == pytest.approx(6.6)        # 330 / 50 mg CaCO3 -> mol/m3


def test_fractionate_conserves_total_cod():
    s = fractionate(total_cod=420.0, tkn=34.4)
    assert sum(s[k] for k in _COD_STATES) == pytest.approx(420.0)


def test_fractionate_closes_tkn_balance():
    f = InfluentFractions()
    s = fractionate(total_cod=420.0, tkn=34.4, ammonia=24.0, fractions=f)
    # ASM1 TKN = SNH + SND + XND + i_XB*XB_H + i_XP*(XP + XI)  (excludes nitrate)
    tkn = (s["SNH"] + s["SND"] + s["XND"]
           + f.iN_xb * s["XB_H"] + f.iN_xp * s["XP"] + f.iN_xi * s["XI"])
    assert tkn == pytest.approx(34.4)


def test_fractions_only_path_is_reasonable():
    # no filtered-COD measurements -> the default fractions drive the split
    s = fractionate(total_cod=400.0, tkn=40.0)
    assert sum(s[k] for k in _COD_STATES) == pytest.approx(400.0)
    assert s["SS"] > 0 and s["XS"] > s["SS"]      # particulate-dominant municipal


def test_the_default_split_of_a_municipal_sewage():
    """400 g COD/m3 and 40 g N/m3 with nothing else measured, worked by hand:
    40.5 % filtered (162) of which 20.2 % of the total is truly soluble (80.8)
    and 11.8 % of the filtered inert (19.116); a fifth of the 81.2 of colloids,
    and 14 % of the total, unbiodegradable; 5 % heterotrophs with a fifth as
    much debris; ammonia 70 % of the TKN and 0.04 g N/g COD in the substrate."""
    s = fractionate(total_cod=400.0, tkn=40.0)
    expected = {
        "SI": 19.116, "SS": 80.8 - 19.116, "XI": 56.0 + 16.24, "XS": 64.96 + 238.0 - 56.0 - 24.0,
        "XB_H": 20.0, "XB_A": 0.0, "XP": 4.0, "SO": 0.0, "SNO": 0.0, "SNH": 28.0,
        "SND": 0.04 * 61.684, "SALK": 7.0,
    }
    expected["XND"] = 40.0 - 28.0 - 0.04 * 61.684 - 0.086 * 20.0 - 0.06 * (4.0 + 72.24)
    assert set(s) == set(expected)
    for name, value in expected.items():
        assert s[name] == pytest.approx(value, rel=1e-12, abs=0), name


def test_every_state_is_a_column_when_the_measurements_are():
    """The states that are a constant or not measured are columns too, a
    measured column is kept, and a measured nitrate is not scaled."""
    cod, tkn = np.array([420.0, 500.0, 380.0]), np.array([34.4, 40.0, 30.0])
    nox = np.array([1.0, 2.0, 3.0])
    s = fractionate(total_cod=cod, tkn=tkn, nox=nox)
    assert all(np.shape(v) == (3,) for v in s.values())
    np.testing.assert_array_equal(s["SNO"], nox)
    np.testing.assert_array_equal(s["SALK"], [7.0, 7.0, 7.0])
    np.testing.assert_array_equal(s["XB_A"], np.zeros(3))
    np.testing.assert_array_equal(fractionate(total_cod=cod, tkn=tkn, nox=1.5)["SNO"], [1.5] * 3)
    assert fractionate(total_cod=420.0, tkn=34.4, nox=1.5)["SNO"] == 1.5


def test_a_state_with_nothing_in_it_is_zero():
    """A fraction of zero, or one the measurements leave nothing for, gives a
    state of exactly zero."""
    none = InfluentFractions(f_xu=0.0, f_cu=0.0, f_oho=0.0)
    s = fractionate(total_cod=400.0, tkn=40.0, soluble_inert_cod=0.0, fractions=none)
    assert (s["SI"], s["XI"], s["XB_H"], s["XP"]) == (0.0, 0.0, 0.0, 0.0)
    all_inert = fractionate(
        total_cod=400.0, tkn=90.0, filtered_cod=400.0, flocculated_filtered_cod=30.0,
        soluble_inert_cod=30.0, fractions=dataclasses.replace(none, f_cu=1.0),
    )
    assert (all_inert["SS"], all_inert["SND"], all_inert["XS"]) == (0.0, 0.0, 0.0)
    assert all_inert["XI"] == pytest.approx(370.0, rel=1e-12)


def test_one_bad_row_of_a_record_is_noticed():
    """One day in three whose measurements disagree is refused, or warned of,
    as it would be alone."""
    good = {"total_cod": np.full(3, 420.0), "tkn": np.full(3, 34.4)}
    with pytest.raises(ValueError, match="ammonia exceeds tkn"):
        fractionate(**good, ammonia=np.array([24.0, 24.0, 35.0]))
    with pytest.warns(UserWarning, match="TKN fractionation does not close"):
        fractionate(**good, ammonia=np.array([24.0, 24.0, 34.3]))
    with pytest.warns(UserWarning, match="COD fractionation does not close"):
        fractionate(total_cod=good["total_cod"], tkn=60.0, filtered_cod=np.array([170.0, 170.0, 418.0]),
                    flocculated_filtered_cod=np.array([85.0, 85.0, 400.0]))


def test_fractionate_is_vectorised_per_row():
    cod = np.array([420.0, 500.0, 380.0])
    tkn = np.array([34.4, 40.0, 30.0])
    s = fractionate(total_cod=cod, tkn=tkn)
    assert s["SS"].shape == (3,)
    # each row equals the scalar call
    for i in range(3):
        si = fractionate(total_cod=float(cod[i]), tkn=float(tkn[i]))
        assert float(s["SS"][i]) == pytest.approx(si["SS"])


def test_fractionate_clamps_negative_states():
    # a tiny COD with a large biomass fraction must not go negative (it warns
    # that COD no longer closes because a fraction clamped to 0)
    with pytest.warns(UserWarning, match="does not close"):
        s = fractionate(total_cod=50.0, tkn=5.0,
                        fractions=InfluentFractions(f_xu=0.5, f_oho=0.5))
    assert all(np.all(np.asarray(v) >= 0.0) for v in s.values())


def test_fractionate_cod_closes_by_default():
    # the six COD states partition total_cod exactly when nothing clamps, and a
    # normal characterization emits no closure warning.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any UserWarning would fail the test
        s = fractionate(total_cod=420.0, tkn=34.4, ammonia=24.0)
    cod = sum(float(s[k]) for k in ("SI", "SS", "XI", "XS", "XB_H", "XP"))
    assert cod == pytest.approx(420.0, rel=1e-9)


def test_fractionate_warns_when_cod_does_not_close():
    # an odd filtered/flocculated split drives a fraction negative -> the clamp
    # adds COD, so the states no longer sum to total_cod.
    with pytest.warns(UserWarning, match="does not close"):
        s = fractionate(total_cod=200.0, filtered_cod=198.0,
                        flocculated_filtered_cod=190.0, tkn=34.0, ammonia=24.0)
    cod = sum(float(s[k]) for k in ("SI", "SS", "XI", "XS", "XB_H", "XP"))
    assert cod > 200.0 + 1e-6   # over-allocated by the clamp


def test_a_small_excess_of_cod_is_warned_of():
    """346 filtered of 420, 336 of it soluble, leaves 8 of biodegradable
    colloids and -10 of particulate: the clamp adds 2 g COD/m3, less than any
    state but XS holds, and the warning still comes."""
    with pytest.warns(UserWarning, match="COD fractionation does not close"):
        s = fractionate(total_cod=420.0, tkn=60.0, filtered_cod=346.0, flocculated_filtered_cod=336.0)
    assert s["XS"] == 0.0
    assert sum(s[k] for k in _COD_STATES) == pytest.approx(422.0, rel=1e-12)


def test_fractionate_rejects_ammonia_above_tkn():
    # TKN includes ammonia, so ammonia > tkn is inconsistent and must raise.
    with pytest.raises(ValueError, match="ammonia exceeds tkn"):
        fractionate(total_cod=420.0, tkn=10.0, ammonia=30.0)
    fractionate(total_cod=420.0, tkn=34.0, ammonia=24.0)   # ammonia <= tkn is fine


@pytest.mark.parametrize("lab", [
    {"total_cod": 400.0, "tkn": 40.0, "ammonia": 28.0},
    {"total_cod": 600.0, "tkn": 50.0},
    {"total_cod": 420.0, "tkn": 34.4, "ammonia": 24.0, "nox": 2.0},
])
def test_characterized_states_carry_the_measured_tkn(asm1, lab):
    # #1322: the XND closure left out XI's nitrogen, so the library's own
    # derived_TKN and the composition's reduced N both read ~11% above the
    # measured TKN (44.33 for TKN 40).
    states = characterize_lab(asm1, lab)
    C = jnp.asarray([states.get(s, 0.0) for s in asm1.species])
    assert float(derived_TKN(C, asm1)) == pytest.approx(lab["tkn"], rel=1e-12)
    reduced_n = float(C @ aquakin.canonical_content(asm1, "N")) - states["SNO"]
    assert reduced_n == pytest.approx(lab["tkn"], rel=1e-12)


def test_fractionate_warns_when_tkn_does_not_close():
    # ammonia nearly all of TKN: the organic N left for XND is negative, so the
    # clamp to 0 adds nitrogen; it says so, as the COD closure does.
    with pytest.warns(UserWarning, match="TKN fractionation does not close"):
        s = fractionate(total_cod=400.0, tkn=20.0, ammonia=19.9)
    assert s["XND"] == 0.0


def test_model_fractions_reads_the_composition_and_keeps_overrides():
    from aquakin.plant.characterize import model_fractions  # new with #1322

    class Model:
        def composition(self):
            return {"XI": {"COD": 1.0, "N": 0.03}, "XB_H": {"COD": 1.0, "N": 0.07},
                    "XP": {"COD": 1.0}}

    f = model_fractions(Model(), {"iN_xb": 0.09})
    assert f.iN_xi == 0.03                        # the composition's
    assert f.iN_xb == 0.09                        # the caller's override wins
    assert f.iN_xp == InfluentFractions().iN_xp   # no N given: the default stays


# --- characterize_influent --------------------------------------------------

def test_characterize_influent_builds_series(asm1):
    inf = characterize_influent(asm1, flow=24000.0, total_cod=420.0, tkn=34.4,
                                ammonia=24.0, alkalinity=330.0,
                                filtered_cod=170.0, flocculated_filtered_cod=85.0,
                                soluble_inert_cod=20.0, T=288.0)
    si = asm1.species_index
    assert float(inf.Q[0]) == 24000.0
    assert float(inf.C[0, si["SS"]]) == pytest.approx(65.0)
    assert float(inf.C[0, si["XB_A"]]) == 0.0      # no autotrophs in raw influent
    assert float(inf.T[0]) == 288.0


def test_characterize_requires_asm1_states():
    ozone = aquakin.load_model("ozone_bromate")
    with pytest.raises(ValueError, match="ASM1 state"):
        characterize_influent(ozone, flow=1.0, total_cod=1.0, tkn=1.0)


# --- read_influent_csv(column_map=...) --------------------------------------

_LAB_CSV = """day,flow_m3d,COD,TKN,NH4-N,Alk,NOx,temp_C
0,24000,420,34.4,24,330,0,11.8
0.5,28000,500,40,28,350,1.5,12.1
1.0,22000,380,30,21,310,0,12.5
"""
_MAP = {"t": "day", "Q": "flow_m3d", "T": "temp_C", "total_cod": "COD",
        "tkn": "TKN", "ammonia": "NH4-N", "alkalinity": "Alk", "SNO": "NOx"}


def test_column_map_fractionates_each_row(asm1):
    # temp_C is in degC; an undeclared T is read in kelvin.
    inf = _influent_from_column_map(_LAB_CSV, asm1, _MAP, None, None, "<t>", {"T": "degC"})
    si = asm1.species_index
    assert inf.t.shape[0] == 3
    assert float(inf.C[0, si["SS"]]) == pytest.approx(
        float(fractionate(total_cod=420.0, tkn=34.4, ammonia=24.0)["SS"]))
    assert float(derived_TKN(inf.C[0], asm1)) == pytest.approx(34.4, rel=1e-12)
    # the directly-mapped NOx column overrides the (zero) fractionated SNO
    assert float(inf.C[1, si["SNO"]]) == 1.5
    assert float(inf.C[0, si["SNO"]]) == 0.0


def test_a_measured_file_is_split_with_the_fractions_given(asm1, tmp_path):
    """``fractions=`` reaches the split of every row of a file: 30 % of the
    400 and 500 g COD/m3 unbiodegradable particulate, instead of 14 %, moves
    the difference from ``XS`` to ``XI`` and nothing else of the COD."""
    path = tmp_path / "lab.csv"
    path.write_text("day,flow,COD,TKN\n0,1000,400,60\n1,1200,500,70\n")
    columns = {"t": "day", "Q": "flow", "total_cod": "COD", "tkn": "TKN"}
    default = aquakin.read_influent_csv(path, asm1, column_map=columns)
    given = aquakin.read_influent_csv(
        path, asm1, column_map=columns, fractions=InfluentFractions(f_xu=0.30)
    )
    moved = np.asarray(given.C - default.C)
    col = asm1.species_index
    np.testing.assert_allclose(moved[:, col["XI"]], [0.16 * 400.0, 0.16 * 500.0], rtol=1e-9)
    np.testing.assert_allclose(moved[:, col["XS"]], [-64.0, -80.0], rtol=1e-9)
    for name in ("SI", "SS", "XB_H", "XP"):
        np.testing.assert_allclose(moved[:, col[name]], 0.0, atol=1e-10)


def test_column_map_requires_total_cod_and_tkn(asm1):
    bad = {"t": "day", "Q": "flow_m3d", "ammonia": "NH4-N"}   # aggregate, no COD/TKN
    with pytest.raises(ValueError, match="total_cod"):
        _influent_from_column_map(_LAB_CSV, asm1, bad, None, None, "<t>")


def test_column_map_unknown_header_raises(asm1):
    bad = {"t": "day", "Q": "flow_m3d", "total_cod": "ghost", "tkn": "TKN"}
    with pytest.raises(ValueError, match="ghost"):
        _influent_from_column_map(_LAB_CSV, asm1, bad, None, None, "<t>")


def test_column_map_direct_species_only(asm1):
    # a file already holding ASM states under renamed headers, no fractionation
    csv = "time,Qm3d,readilyCOD,amm\n0,1000,55,30\n1,1200,60,32\n"
    cm = {"t": "time", "Q": "Qm3d", "SS": "readilyCOD", "SNH": "amm"}
    inf = _influent_from_column_map(csv, asm1, cm, None, None, "<t>")
    si = asm1.species_index
    assert float(inf.C[0, si["SS"]]) == 55.0
    assert float(inf.C[1, si["SNH"]]) == 32.0
    assert float(inf.C[0, si["XS"]]) == 0.0        # unmapped -> zero


def test_column_map_converts_aggregates_from_the_unit_their_header_states(asm1):
    """A COD in kg/m3, or as the oxygen it demands, and a TKN in kg/m3 give the
    split of the same measurements in g/m3; they were read as 0.42 and 0.0344
    g/m3. An alkalinity in moles is refused: it is read as mg CaCO3/L."""
    csv = ("day,flow,COD [{}],TKN [kg N/m3],NH4 [mg/L],Alk [mg CaCO3/L]\n"
           "0,100,{},0.0344,24,330\n1,100,{},0.0344,24,330\n")
    cm = {"t": "day", "Q": "flow", "tkn": "TKN [kg N/m3]", "ammonia": "NH4 [mg/L]",
          "alkalinity": "Alk [mg CaCO3/L]"}
    expected = fractionate(total_cod=420.0, tkn=34.4, ammonia=24.0, alkalinity=330.0)
    for unit, value, given in (("kg COD/m3", 0.42, None), ("mg O2/L", 420.0, None),
                               ("mg/L as COD", 420.0, {"total_cod": "g COD/m3"}),
                               ("kilograms", 0.42, {"total_cod": "kg COD/m3"})):
        inf = _influent_from_column_map(csv.format(unit, value, value), asm1,
                                        cm | {"total_cod": f"COD [{unit}]"}, None, None, "<t>", given)
        for sp, v in expected.items():
            assert float(inf.C[0, asm1.species_index[sp]]) == pytest.approx(float(v), rel=1e-12), sp
    moles = csv.format("mg/L", 420, 420).replace("mg CaCO3/L", "mol/m3")
    with pytest.raises(ValueError, match="has alkalinity in 'mol/m3', which is not a unit"):
        _influent_from_column_map(moles, asm1, cm | {"total_cod": "COD [mg/L]", "alkalinity": "Alk [mol/m3]"},
                                  None, None, "<t>")


def test_a_measurement_in_a_unit_that_cannot_be_read_is_refused(asm1):
    """The message gives the entry of ``units=`` that settles it, which works as
    written; a ``units=`` entry that contradicts the header, or cannot be read
    itself, is refused too."""
    csv = "day,flow,COD [mg/L as COD],TKN\n0,100,420,34.4\n1,100,420,34.4\n"
    cm = {"t": "day", "Q": "flow", "total_cod": "COD [mg/L as COD]", "tkn": "TKN"}

    def read(units, text=csv, columns=cm):
        return _influent_from_column_map(text, asm1, columns, None, None, "<t>", units)

    with pytest.raises(ValueError, match=re.escape("'mg/L as COD' of the column 'COD [mg/L as COD]'")) as e:
        read(None)
    entry = ast.literal_eval(re.search(r"units=(\{.*?\})", str(e.value))[1])
    assert entry == {"total_cod": "g COD/m3"}
    assert float(read(entry).C[0, asm1.species_index["SS"]]) == pytest.approx(
        float(fractionate(total_cod=420.0, tkn=34.4)["SS"]), rel=1e-12)
    with pytest.raises(ValueError, match="has total_cod in 'ppm', which is not a unit"):
        read({"total_cod": "ppm"})
    kg = csv.replace("mg/L as COD", "kg COD/m3")
    with pytest.raises(ValueError, match="states total_cod in 'kg COD/m3' in its header, but units"):
        read({"total_cod": "mg/L"}, kg, cm | {"total_cod": "COD [kg COD/m3]"})


# ----- the model's declared units ---------------------------------------------------

_LAB = {"total_cod": 420.0, "tkn": 34.4, "ammonia": 24.0, "alkalinity": 330.0}


def test_characterize_lab_gives_states_in_the_models_units(asm1, asm1_kg):
    """The split is made in g/m3 (SALK in mol/m3) and converted to each state's
    declared unit: a model with its COD in kgCOD/m3 gets each COD state 1000
    times smaller and its nitrogen and alkalinity unchanged; one with SALK in
    kmol/m3 gets it 1000 times smaller."""
    in_g = characterize_lab(asm1, _LAB)
    model = dataclasses.replace(asm1_kg, species_units={**asm1_kg.species_units, "SALK": "kmol/m3"})
    in_kg = characterize_lab(model, _LAB)
    for name, value in in_g.items():
        scale = 1e-3 if name in ("SI", "SS", "XI", "XS", "XB_H", "XB_A", "XP", "SALK") else 1.0
        assert in_kg[name] == pytest.approx(value * scale, rel=1e-12), name
    # The COD states still add up to the measured total COD, in kg.
    cod = sum(in_kg[s] for s in ("SI", "SS", "XI", "XS", "XB_H", "XB_A", "XP"))
    assert cod == pytest.approx(420.0e-3, rel=1e-12)


def test_column_map_fractionates_into_the_models_units(asm1_kg):
    """An influent CSV's aggregate columns are split per row into the model's
    units, as ``characterize_lab`` does."""
    text = "time,flow,cod,tkn\n0,100,420,34.4\n1,100,600,50\n"
    column_map = {"t": "time", "Q": "flow", "total_cod": "cod", "tkn": "tkn"}
    series = _influent_from_column_map(text, asm1_kg, column_map, None, ",", "<t>")
    for row, lab in enumerate([{"total_cod": 420.0, "tkn": 34.4}, {"total_cod": 600.0, "tkn": 50.0}]):
        want = characterize_lab(asm1_kg, lab)
        got = {s: float(series.C[row, asm1_kg.species_index[s]]) for s in want}
        assert got == pytest.approx(want, rel=1e-12)
    assert float(series.C[0, asm1_kg.species_index["SI"]]) < 1.0  # kg, not g


def test_characterize_lab_refuses_a_state_in_another_quantity(asm1):
    """``SNH`` declared in moles cannot take the measured g N/m3, so the split
    raises, naming it; a state that comes out zero (``SO``) is not refused, and
    declaring ``SNH`` in a mass per volume, as the message advises, works."""
    molar = dataclasses.replace(
        asm1, species_units={**asm1.species_units, "SNH": "mol/m3", "SO": "mol/m3"}
    )
    with pytest.raises(ValueError, match="lab: SNH is measured in g/m3, which model 'asm1' cannot take"):
        characterize_lab(molar, _LAB)
    with pytest.raises(ValueError, match="lab: SNH is measured in g/m3"):  # one empty day of two
        in_model_units(molar, {"SNH": np.array([0.0, 24.0])})
    fixed = dataclasses.replace(molar, species_units={**molar.species_units, "SNH": "mg/L"})
    states = characterize_lab(fixed, _LAB)
    assert states["SNH"] == pytest.approx(24.0, rel=1e-12)
    assert states["SO"] == 0.0
