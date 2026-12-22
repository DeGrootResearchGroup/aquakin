"""Measured channels of a model's stream: what each channel weighs, across every
shipped model family, following the run's composition parameters, and the unit
it measures in. These read the model only; the plant-wide tests are in
``tests/integration/test_plant_measures.py``."""

import dataclasses
import os
import warnings
from pathlib import Path

import numpy as np
import pytest

import aquakin
from aquakin.plant import Measure
from aquakin.plant.measures import KEYWORDS, measure_map
from aquakin.utils.composition import composition_table


def _species(model, channel):
    """The species a channel weighs, as a set."""
    W = measure_map(model, (channel,)).W[:, 0]
    return {s for s, w in zip(model.species, W, strict=True) if w}


# Per family: the species of some channels. A channel listed as None is one the
# model cannot give (no composition for it), and must raise. COD, TKN and TN are
# checked against the composition table for every family.
FAMILIES = {
    "asm1": {
        "COD": {"SI", "SS", "XI", "XS", "XB_H", "XB_A", "XP"},
        "NOx": {"SNO"},
        "TP": None,
        "TSS": {"XI", "XS", "XB_H", "XB_A", "XP"},
    },
    "asm2d": {"NOx": {"SNO3"}, "TSS": {"XTSS"}},
    "asm3": {"NOx": {"SNOX"}, "TP": None, "TSS": {"XSS"}},
    "asm3_2step_n2o": {"NOx": {"SNO2", "SNO3"}, "TP": None},
    "asm3_biop": {"NOx": {"SNO"}},
    # Nitrate and nitrite oxidized; NO, N2O and N2 gases; hydroxylamine Kjeldahl.
    "asmn_n2o": {"NOx": {"SNO2", "SNO3"}},
    # A nitrate named as no ASM names it.
    "wats_sewer": {"NOx": {"S_NO"}},
    "adm1": {
        "NOx": None,
        "TP": None,
        "TSS": {"X_c", "X_ch", "X_pr", "X_li", "X_su", "X_aa", "X_fa", "X_c4", "X_pro", "X_ac", "X_h2", "X_I"},
    },
}


@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_channels_of_every_model_family(name):
    m = aquakin.load_model(name)
    table = composition_table(m)
    for channel, expected in FAMILIES[name].items():
        if expected is None:
            with pytest.raises(KeyError, match=(f"model '{name}' (carries nothing measured as "
                                                f"{channel}|has no {channel} species)")):
                measure_map(m, (channel,))
        else:
            assert _species(m, channel) == expected, channel
    species = set(m.species)
    gases = {s for s in species if s.startswith("S_gas_")}
    gases |= {"SN2", "SN2O"} & species
    if "SNO3" in species and "SNO" in species:
        gases.add("SNO")  # nitric oxide
    # COD: the positive-COD species, without electron acceptors or gases.
    cod = _species(m, "COD")
    assert not cod & gases and not cod & {"SO", "SO2", "S_h2", "S_ch4"}
    assert all(table[s].get("COD", 0.0) > 0 for s in cod)
    # TN = TKN + NOx, none of them seeing the dissolved gases.
    tn, tkn = _species(m, "TN"), _species(m, "TKN")
    nox = _species(m, "NOx") if FAMILIES[name].get("NOx", 1) is not None else set()
    assert tn == tkn | nox and not tkn & nox and not tn & gases
    assert tkn == {s for s in species if table[s].get("N", 0.0)} - nox - gases
    W = measure_map(m, ("TKN", "NOx", "TN") if nox else ("TKN", "TN")).W
    np.testing.assert_allclose(W[:, -1], W[:, :-1].sum(axis=1), atol=1e-15)


_NITRIFYING = """\
model: {{name: nitrifying}}
species:
  - {{name: ammonium, units: g_N/m3, composition: {{N: 1.0}}}}
  - {{name: nitrate, units: g_N/m3, composition: {{COD: -4.571, N: 1.0}}{form}}}
  - {{name: oxygen, units: g_O2/m3, composition: {{COD: -1.0}}}}
reactions:
  - name: nitrification
    rate: "k * [ammonium]"
    parameters: {{k: {{value: 1.0, units: 1/d}}}}
    stoichiometry: {{ammonium: -1, nitrate: 1, oxygen: -4.571}}
"""


def _nitrifying(tmp_path, form=""):
    """A model whose nitrate is named as no shipped model names it, declaring ``form``."""
    path = tmp_path / "nitrifying.yaml"
    path.write_text(_NITRIFYING.format(form=form and f", nitrogen_form: {form}"))
    return path


def test_an_undeclared_nitrogen_acceptor_warns_and_declaring_it_classifies_it(tmp_path):
    """Nitrogen with a negative COD and no ``nitrogen_form`` warns at load and
    counts in TKN; declaring the form the warning names files it there."""
    with pytest.warns(UserWarning, match=r"\['nitrate'\] carry nitrogen and a negative COD"):
        undeclared = aquakin.load_model_from_file(_nitrifying(tmp_path))
    assert _species(undeclared, "TKN") == {"ammonium", "nitrate"}

    expected = {"oxidized": ({"ammonium"}, {"nitrate"}, {"ammonium", "nitrate"}),
                "gas": ({"ammonium"}, set(), {"ammonium"}),
                "kjeldahl": ({"ammonium", "nitrate"}, set(), {"ammonium", "nitrate"})}
    for form, (tkn, nox, tn) in expected.items():
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = aquakin.load_model_from_file(_nitrifying(tmp_path, form))
        assert _species(model, "TKN") == tkn, form
        assert _species(model, "TN") == tn, form
        if nox:
            assert _species(model, "NOx") == nox
        else:
            with pytest.raises(KeyError, match="'nitrifying' carries nothing measured as NOx"):
                measure_map(model, ("NOx",))


def test_a_nitrogen_form_needs_a_nitrogen_content(tmp_path):
    path = tmp_path / "formless.yaml"
    path.write_text(_NITRIFYING.format(form="").replace(
        "composition: {N: 1.0}}", "composition: {}, nitrogen_form: kjeldahl}"
    ))
    with pytest.raises(ValueError, match="'ammonium' sets nitrogen_form but its composition "
                                         "declares no nitrogen"):
        aquakin.load_model_from_file(path)


def test_composition_weights_follow_the_parameters():
    m = aquakin.load_model("asm1")
    mm = measure_map(m, ("TN", "COD"))
    assert mm.params == ("i_XB", "i_XP")
    p = np.asarray(m.default_parameters(), float).copy()
    p[m.param_index["i_XB"]] = 0.07
    moved = composition_table(m, params=p)
    W = mm.W + np.tensordot(p[[m.param_index[n] for n in mm.params]] - mm.theta0, mm.dW, axes=1)
    assert W[m.species_index["XB_H"], 0] == pytest.approx(moved["XB_H"]["N"], rel=1e-12)
    assert W[m.species_index["XB_H"], 0] == pytest.approx(0.07, rel=1e-12)
    np.testing.assert_array_equal(W[:, 1], mm.W[:, 1])  # COD does not depend on i_XB


def test_a_species_named_like_a_keyword_and_bad_channels():
    asm1 = aquakin.load_model("asm1")
    with pytest.raises(KeyError, match=r"Unknown observed channel 'SNHH'.*Did you mean: SNH"):
        measure_map(asm1, ("SNHH",))
    with pytest.raises(KeyError, match="'SSS', which is not a species"):
        measure_map(asm1, (Measure("x", {"SSS": 1.0}),))
    with pytest.raises(TypeError, match="a channel is"):
        measure_map(asm1, (3,))
    with pytest.raises(ValueError, match="at least one channel"):
        measure_map(asm1, ())
    assert set(KEYWORDS) >= {"Q", "T", "TKN", "NOx", "TN"}


def test_a_model_file_extending_a_shipped_model_has_its_composition():
    """The BSM2 project's 15 degC ASM1 extends the shipped ASM1 with its own
    composition parameters, which its TN follows."""
    path = (
        Path(__file__).parents[2] / "aquakin" / "projects" / "bsm2" / "models" / "asm1_bsm2.yaml"
    )
    m = aquakin.load_model_from_file(path)
    assert composition_table(m)["XB_H"]["N"] == pytest.approx(0.08)
    assert measure_map(m, ("TN",)).W[m.species_index["XB_H"], 0] == pytest.approx(0.08)


def test_a_file_model_named_like_a_shipped_one_borrows_no_table(tmp_path):
    """A model taking a shipped name gets that model's composition only if it
    has that model's species."""
    from aquakin.utils.composition import composition_base

    path = tmp_path / "asm1.yaml"
    path.write_text("model:\n  name: asm1\n  extends: asm3\n")
    impostor = aquakin.load_model_from_file(path)
    assert composition_base(impostor) is None
    assert composition_base(aquakin.load_model("asm1")) == "asm1"


def test_channels_a_model_cannot_give_or_name_twice(tmp_path):
    with pytest.raises(KeyError, match="no COD for model 'ozone_bromate'"):
        measure_map(aquakin.load_model("ozone_bromate"), ("COD",))
    text = (Path(__file__).parents[1] / "fixtures" / "simple_model.yaml").read_text()
    path = tmp_path / "tn.yaml"
    path.write_text(
        text.replace("simple_decay", "tn_decay").replace("name: B", "name: TN").replace("B:", "TN:")
    )
    model = aquakin.load_model_from_file(path)
    assert model.species == ("A", "TN") or list(model.species) == ["A", "TN"]
    with pytest.raises(KeyError, match="'TN' is both a species"):
        measure_map(model, ("TN",))


def test_the_composition_base_of_file_chains(tmp_path):
    from aquakin.utils.composition import composition_base

    (tmp_path / "base.yaml").write_text("model:\n  name: base1\n  extends: asm1\n")
    (tmp_path / "top.yaml").write_text("model:\n  name: top1\n  extends: base.yaml\n")
    top = aquakin.load_model_from_file(tmp_path / "top.yaml")
    assert composition_base(top) == "asm1"
    # A base with other species gives no base.
    (tmp_path / "more.yaml").write_text(
        "model:\n  name: more\n  extends: asm1\n"
        "species:\n  - {name: XEXTRA, units: g/m3, default_concentration: 0.0, composition: {}}\n"
    )
    assert composition_base(aquakin.load_model_from_file(tmp_path / "more.yaml")) is None
    # The base is the chain the model was built from, recorded when it was
    # loaded: a file of the chain removed since does not change it.
    (tmp_path / "base.yaml").unlink()
    assert composition_base(top) == "asm1"


def test_a_file_chain_edited_after_loading_keeps_the_base_it_was_built_from(tmp_path):
    """Editing a base into a loop after loading leaves the loaded model's base
    as it was built; only a reload reads the edit (and refuses the loop)."""
    from aquakin.utils.composition import composition_base

    (tmp_path / "a.yaml").write_text("model:\n  name: a1\n  extends: b.yaml\n")
    (tmp_path / "b.yaml").write_text("model:\n  name: b1\n  extends: asm1\n")
    model = aquakin.load_model_from_file(tmp_path / "a.yaml")
    assert composition_base(model) == "asm1"
    (tmp_path / "b.yaml").write_text("model:\n  name: b1\n  extends: a.yaml\n")
    assert composition_base(model) == "asm1"
    with pytest.raises(ValueError, match="cyclic 'extends' chain"):
        aquakin.load_model_from_file(tmp_path / "a.yaml")


def test_a_base_named_with_a_windows_separator_is_a_file(tmp_path):
    """A backslash makes an ``extends:`` a path, for the loader and so for the
    composition base, which reads the chain the loader recorded."""
    from aquakin.utils.composition import composition_base

    # The base ``sub\inner`` (no ``.yaml``): a file in a folder where a backslash
    # separates paths, a file with a backslash in its name where it does not.
    inner = tmp_path / "sub" / "inner" if os.sep == "\\" else tmp_path / "sub\\inner"
    inner.parent.mkdir(exist_ok=True)
    inner.write_text("model:\n  name: inner\n  extends: asm1\n")
    (tmp_path / "top.yaml").write_text("model:\n  name: outer\n  extends: 'sub\\inner'\n")
    model = aquakin.load_model_from_file(tmp_path / "top.yaml")
    assert [kind for kind, _ in model._aquakin_source.bases] == ["file", "shipped"]
    assert composition_base(model) == "asm1"


def test_a_keyword_in_a_custom_channel_follows_the_composition_parameters():
    """The weights of COD/TN/... move with the parameters of the run, so a
    channel built on one must move with them too -- otherwise a fit of ``i_XB``
    would see a custom TN but not its sensitivity."""
    m = aquakin.load_model("asm1")
    tn = measure_map(m, ("TN",))
    half = measure_map(m, ("half_TN = 0.5*TN",))
    assert half.params == tn.params == ("i_XB", "i_XP")
    np.testing.assert_allclose(half.W[:, 0], 0.5 * tn.W[:, 0])
    np.testing.assert_allclose(half.dW, 0.5 * tn.dW)

    # A channel built only on species does not depend on them.
    assert measure_map(m, ("x = [SNH]",)).params == ()


def test_the_unit_of_each_kind_of_channel():
    """A species is in its declared unit, the keywords in theirs, and a measure
    in the unit its terms share; terms in different units have none."""
    from aquakin.plant.measures import channel_unit

    asm1 = aquakin.load_model("asm1")
    asm2d = aquakin.load_model("asm2d")
    expected = {
        "SNH": asm1.species_units["SNH"],
        "Q": "m3/h",
        "T": "K",
        "COD": "g_COD/m3",
        "TN": "g_N/m3",
        "TSS": "g/m3",
        "sCOD = [SS] + [SI]": asm1.species_units["SS"],
        Measure("cod_and_flow", keywords={"COD": 1.0}, flow=0.0): "g_COD/m3",
        Measure("heat", temperature=2.0): "K",
        Measure("nothing"): "",
    }
    for channel, unit in expected.items():
        assert channel_unit(asm1, channel, "h") == unit, channel
    assert channel_unit(asm1, "Q", None) == ""
    assert channel_unit(asm2d, "TP", "d") == "g_P/m3"
    # A model with a lumped TSS state measures TSS in that state's unit.
    assert channel_unit(asm2d, "TSS", "d") == asm2d.species_units["XTSS"]
    for mixed in ("Mix = [SNH] + [SS]", Measure("m", {"SS": 1.0}, flow=1.0)):
        with pytest.raises(ValueError, match="has no single unit"):
            channel_unit(asm1, mixed, "d")
    with pytest.raises(KeyError, match="Unknown observed channel 'nope'"):
        channel_unit(asm1, "nope", "d")


def test_a_reports_measurement_labels_are_the_units_of_its_values(asm1, adm1, asm2d):
    """A results label for COD, TKN, ... is the unit the channel's value is in:
    ADM1's COD is computed in g COD/m3 (its kg content times 1000), and was once
    labelled with its species' kg COD/m3."""
    from aquakin.core.units import prettify_units
    from aquakin.plant.measures import channel_unit
    from aquakin.plant.saved.index import measure_units

    labels = measure_units(adm1)
    assert labels["COD"] == "g_COD/m³" and labels["TN"] == "g_N/m³"
    assert "NOx" not in labels  # ADM1 gives no NOx
    for model in (asm1, adm1):
        for keyword, label in measure_units(model).items():
            assert label == prettify_units(channel_unit(model, keyword, None)), keyword
    # A lumped TSS state declared without a unit gives TSS no label.
    blank = dataclasses.replace(asm2d, species_units={**asm2d.species_units, "XTSS": ""})
    assert "TSS" not in measure_units(blank) and "TP" in measure_units(blank)


def test_no_channels_measures_every_species():
    """``channels=None`` is the identity: each species is its own channel, with
    no flow, temperature or composition parameter in it."""
    m = aquakin.load_model("asm1")
    n = m.n_species
    mm = measure_map(m, None)
    np.testing.assert_array_equal(mm.W, np.eye(n))
    np.testing.assert_array_equal(mm.q, np.zeros(n))
    np.testing.assert_array_equal(mm.t, np.zeros(n))
    assert mm.params == ()
    assert mm.theta0.shape == (0,)
    assert mm.dW.shape == (0, n, n)
    with pytest.raises(ValueError, match=r"^an observable must measure at least one channel$"):
        measure_map(m, ())


def test_the_unit_of_a_measure_s_keyword_and_flow_terms():
    """A measure's keyword and flow terms are in the units the bare keywords are:
    the flow per the plant's clock, TSS in the model's lumped species' unit."""
    from aquakin.plant.measures import channel_unit

    asm1, asm2d = aquakin.load_model("asm1"), aquakin.load_model("asm2d")
    assert channel_unit(asm1, Measure("q", keywords={"Q": 1.0}), "h") == "m3/h"
    assert channel_unit(asm1, Measure("f", flow=2.0), "h") == "m3/h"
    assert channel_unit(asm1, Measure("f", flow=2.0), None) == ""
    tss = Measure("tss", keywords={"TSS": 1.0})
    assert channel_unit(asm2d, tss, "d") == asm2d.species_units["XTSS"]
    with pytest.raises(ValueError, match=r"it adds terms in 'g_N/m³', 'g_COD/m³', so its"):
        channel_unit(asm1, "Mix = [SNH] + [SS]", "d")



def test_each_channel_s_species_flow_and_temperature_coefficients():
    """A channel is ``W.T @ C + q*Q + t*T``: a species is its own state with
    weight one, ``Q`` is the flow alone and ``T`` the temperature alone, and a
    measure adds its terms' coefficients to its own flow and temperature."""
    asm1, asm2d = aquakin.load_model("asm1"), aquakin.load_model("asm2d")
    mm = measure_map(asm1, ("SNH", "Q", "T", "TSS"))
    snh = asm1.species_index["SNH"]
    np.testing.assert_array_equal(mm.W[:, 0], np.eye(asm1.n_species)[snh])
    np.testing.assert_array_equal(mm.W[:, 1:3], 0.0)
    np.testing.assert_array_equal(mm.q, [0.0, 1.0, 0.0, 0.0])
    np.testing.assert_array_equal(mm.t, [0.0, 0.0, 1.0, 0.0])
    # A composition channel weighs the stream alone, too.
    composition = measure_map(asm1, ("COD", "TN"))
    np.testing.assert_array_equal(composition.q, [0.0, 0.0])
    np.testing.assert_array_equal(composition.t, [0.0, 0.0])
    # A lumped TSS state is the TSS, with weight one.
    tss = measure_map(asm2d, ("TSS",))
    np.testing.assert_array_equal(tss.W[:, 0], np.eye(asm2d.n_species)[asm2d.species_index["XTSS"]])
    assert (tss.q[0], tss.t[0]) == (0.0, 0.0)
    # Keyword terms of a measure carry no flow or temperature of their own ...
    kw = measure_map(asm2d, (Measure("k", keywords={"TSS": 1.0, "COD": 1.0}),))
    assert (kw.q[0], kw.t[0]) == (0.0, 0.0)
    # ... except T, which adds to the measure's own temperature coefficient.
    m = Measure("m", {"SNH": 2.5}, keywords={"COD": 1.0, "T": 2.0}, temperature=1.0)
    mixed = measure_map(asm1, (m,))
    assert (mixed.q[0], mixed.t[0]) == (0.0, 3.0)
    assert mixed.W[snh, 0] == 2.5 + measure_map(asm1, ("COD",)).W[snh, 0]


def test_a_model_without_tss_says_how_to_give_it():
    # Metal precipitates settle but carry no COD, so nothing counts as TSS.
    with pytest.raises(
        KeyError,
        match=r"model 'precipitation_metal_phosphate' has no TSS species: no particulate of it "
        r"carries COD; give its TSS as Measure\('TSS', \{species: factor, \.\.\.\}\)",
    ):
        measure_map(aquakin.load_model("precipitation_metal_phosphate"), ("TSS",))


def test_a_measure_naming_an_unknown_species_suggests_one():
    with pytest.raises(KeyError, match=r"'SNHH', which is not a species.*Did you mean: SNH"):
        measure_map(aquakin.load_model("asm1"), (Measure("x", {"SNHH": 1.0}),))


def test_a_non_affine_content_s_slope_is_a_fine_central_difference():
    """asm2d's phosphorus content of the metal phosphate depends on its molar
    mass through a quotient, so the slope ``dW`` is only as good as the step it
    was taken with: it must match a much finer central difference."""
    from aquakin.plant.measures import _weights

    m = aquakin.load_model("asm2d")
    mm = measure_map(m, ("TP",))
    i = mm.params.index("fMeP_PO4_MW")
    k = m.param_index["fMeP_PO4_MW"]
    p = np.asarray(m.default_parameters(), float)
    eps = abs(p[k]) * 1e-6
    up, down = p.copy(), p.copy()
    up[k] += eps
    down[k] -= eps
    reference = (_weights(m, ("TP",), up)[0] - _weights(m, ("TP",), down)[0]) / (2 * eps)
    assert np.abs(reference).max() > 0  # the content does depend on it
    # The map's own step (1e-3 relative) leaves a truncation error of order 1e-6.
    np.testing.assert_allclose(mm.dW[i], reference, rtol=1e-5, atol=0)


def test_channels_with_no_parameter_have_no_slopes(asm1):
    mm = measure_map(asm1, ("SNH", "COD"))
    assert mm.params == ()
    assert mm.dW.shape == (0, asm1.n_species, 2)


def test_weights_follow_a_single_composition_parameter(asm1):
    """``weights_at`` moves the weights with every parameter it is given, one
    included: TN on biomass follows ``i_XB`` alone when that is all it gets."""
    from aquakin.plant.measures import weights_at

    tn = measure_map(asm1, ("TN",))
    assert tn.params[0] == "i_XB"
    k = asm1.param_index["i_XB"]
    p = np.asarray(asm1.default_parameters(), float).copy()
    p[k] = 0.07
    moved = np.asarray(weights_at(tn.W, np.asarray([k]), tn.theta0[:1], tn.dW[:1], p))
    assert moved[asm1.species_index["XB_H"], 0] == pytest.approx(0.07, rel=1e-12)
    assert tn.W[asm1.species_index["XB_H"], 0] == pytest.approx(0.086, rel=1e-12)


def test_every_keyword_has_its_own_weights(asm2d):
    """``_keyword`` ends on TSS, so a keyword added to ``KEYWORDS`` without a
    case of its own would read as TSS: each keyword's weights must be its own.
    asm2d gives every keyword (it carries phosphorus and a lumped TSS)."""
    from aquakin.plant.measures import _keyword, _tss_weights

    params = asm2d.default_parameters()
    tss = _tss_weights(asm2d)
    expected_q_t = {"Q": (1.0, 0.0), "T": (0.0, 1.0)}
    seen = {}
    for keyword in KEYWORDS:
        w, q, t = _keyword(asm2d, keyword, params)
        assert (q, t) == expected_q_t.get(keyword, (0.0, 0.0)), keyword
        seen[keyword] = w
    np.testing.assert_array_equal(seen["TSS"], tss)
    for keyword in set(KEYWORDS) - {"TSS", "Q", "T"}:
        assert np.any(seen[keyword]) and not np.array_equal(seen[keyword], tss), keyword
    for keyword in ("Q", "T"):
        assert not np.any(seen[keyword]), keyword


# --- composition channels as exact expressions -------------------------------


def test_asm1_tkn_and_soluble_cod_expressions_are_the_bsm1_definitions(asm1):
    """BSM1 defines TKN = SNH + SND + XND + i_XB (XB_H + XB_A) + i_XP (XP + XI),
    and the soluble COD of a filtered sample is SI + SS."""
    from aquakin.plant.measures import composition_expression

    assert composition_expression(asm1, "TKN") == (
        "i_XP*[XI] + i_XB*[XB_H] + i_XB*[XB_A] + i_XP*[XP] + [SNH] + [SND] + [XND]"
    )
    assert composition_expression(asm1, "COD", phase="soluble") == "[SI] + [SS]"


@pytest.mark.parametrize(
    ("name", "keywords"),
    [("asm1", ("COD", "TKN", "NOx", "TN")), ("asm2d", ("COD", "TKN", "NOx", "TN", "TP"))],
)
def test_composition_expressions_equal_the_channel_weights(name, keywords, request):
    """Read exactly, each expression's weight on each species is the channel's,
    at the default parameters and at others (asm2d's TP reads 1 / fMeP_PO4_MW,
    which is not affine)."""
    from fractions import Fraction

    from aquakin.core.rational import exact, rational_system
    from aquakin.core.rational_expr import Symbol, evaluate
    from aquakin.plant.measures import _composition_weights, composition_expression

    model = request.getfixturevalue(name)
    system = rational_system(
        model, observables={k: composition_expression(model, k) for k in keywords}
    )
    defaults = np.asarray(model.default_parameters())
    for params in (defaults, defaults * 1.05):
        values = {Symbol("parameter", p): exact(params[model.param_index[p]]) for p in system.parameters}
        for keyword in keywords:
            expected = _composition_weights(model, keyword, params)
            for j, species in enumerate(model.species):
                point = {**values, **{Symbol("state", s): Fraction(s == species) for s in model.species}}
                got = float(evaluate(system.output(keyword), point))
                assert got == pytest.approx(expected[j], rel=1e-12, abs=0), (keyword, species)


def test_adm1_writes_its_composition_channels_in_its_parameters(adm1):
    """ADM1 declares its composition (#1614), so its channels are expressions of
    its ``N_*`` fractions, in grams per gram of its kg COD species; dissolved
    hydrogen and methane, declared ``dissolved_gas``, are not in COD."""
    from aquakin.plant.measures import composition_expression

    tkn = composition_expression(adm1, "TKN").split(" + ")
    assert "(14 * N_bac)*1000.0*[X_su]" in tkn and "14.0*1000.0*[S_IN]" in tkn
    cod = composition_expression(adm1, "COD").split(" + ")
    assert "1000.0*[S_ac]" in cod
    assert not {"1000.0*[S_h2]", "1000.0*[S_ch4]"} & set(cod)


def test_a_content_parameter_at_zero_stays_in_the_expression(asm2d):
    """asm2d's iP_SI defaults to 0, so SI weighs nothing in TP at the defaults,
    yet the expression keeps its term: the parameter is an unknown there."""
    from aquakin.plant.measures import composition_expression

    assert asm2d.default_parameters()[asm2d.param_index["iP_SI"]] == 0.0
    assert "iP_SI*[SI]" in composition_expression(asm2d, "TP").split(" + ")


def test_a_composition_term_writes_its_unit_factor():
    """A model with ADM1's content units weighs kg COD by 1000."""
    from aquakin.plant.measures import _term

    assert _term("i_X", 1000.0, "X") == "i_X*1000.0*[X]"
    assert _term(0.5, 1.0, "X") == "0.5*[X]"
    assert _term("1 / f", 1.0, "X") == "(1 / f)*[X]"
    assert _term(1.0, 1.0, "X") == "[X]"


@pytest.mark.parametrize(
    ("name", "kwargs", "error", "match"),
    [
        ("asm1", {"keyword": "TSS"}, ValueError, "'TSS' is not a composition channel"),
        ("asm1", {"keyword": "COD", "phase": "gas"}, ValueError, "'gas' is not a phase"),
        ("asm1", {"keyword": "TP"}, KeyError, "carries nothing measured as TP"),
        ("ozone_bromate", {"keyword": "COD"}, KeyError, "declares no composition: its COD has no expression in its parameters"),
    ],
)
def test_composition_expression_errors(name, kwargs, error, match, request):
    from aquakin.plant.measures import composition_expression

    with pytest.raises(error, match=match):
        composition_expression(request.getfixturevalue(name), **kwargs)


def test_asmn_n2o_counts_the_inert_organic_nitrogen_as_asm1_does(asm1, asmn_n2o):
    """``asmn_n2o``'s inert particulates carry its debris content i_XD, as
    ASM1's carry i_XP (both 0.06 g N/g COD), so TKN and TN weigh XI alike."""
    for channel in ("TKN", "TN"):
        weights = [measure_map(m, (channel,)).W[m.species_index["XI"], 0] for m in (asm1, asmn_n2o)]
        assert weights == [pytest.approx(0.06, rel=1e-12)] * 2
