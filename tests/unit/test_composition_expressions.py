"""A declared composition may be written as expressions of parameters.

A species' ``composition:`` content may be a number or an expression of
parameters and numbers. The table is compiled once and evaluated at the
parameter vector a caller gives, so the conservation check, measured channels
and the mass balance's content vectors all follow a calibrated fraction. A
species flagged ``excluded_from_lab_cod`` carries no COD under the lab-COD
convention. A model declares a composition on every species or on none, and
``auto`` refuses to balance on an expression content.
"""

import numpy as np
import pytest

import aquakin
from aquakin.plant.measures import measure_map
from aquakin.utils.composition import canonical_content
from tests.helpers import write_yaml

# Growth on S with yield Y; the biomass carries i_N of nitrogen, which the
# ammonia coefficient supplies, so COD and N balance at every Y and i_N.
_MODEL = """
model: {name: n_toy}
parameters:
  i_N: {value: 0.08}
  Y: {value: 0.6}
species:
  - {name: S, units: gCOD/m3, composition: {COD: 1.0, N: 0.03}}
  - {name: X, units: gCOD/m3, composition: {COD: 1.0, N: i_N}}
  - {name: NH, units: gN/m3, composition: {N: 1.0}}
  - {name: O, units: gO2/m3, composition: {COD: -1.0}}
  - {name: NO3, units: gN/m3, composition: {COD: "-32/7", N: 1.0}, excluded_from_lab_cod: true}
  - {name: C, units: gC/m3, composition: {}}
reactions:
  - name: growth
    rate: "mu * [S] * [X]"
    parameters: {mu: {value: 1.0}}
    stoichiometry: {S: "-1/Y", X: 1, O: "-(1-Y)/Y", NH: "0.03/Y - i_N"}
"""


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return aquakin.load_model_from_file(write_yaml(tmp_path_factory.mktemp("toy"), _MODEL))


def _with(model, **values):
    p = np.asarray(model.default_parameters(), float).copy()
    for name, value in values.items():
        p[model.param_index[name]] = value
    return p


def test_an_expression_content_is_evaluated_at_the_parameters(model):
    assert model.species_composition["X"] == {"COD": 1.0, "N": "i_N"}
    assert model.composition()["X"] == {"COD": 1.0, "N": 0.08}
    assert model.composition(params=_with(model, i_N=0.11))["X"] == {"COD": 1.0, "N": 0.11}
    assert model.composition()["NO3"]["COD"] == pytest.approx(-32 / 7, rel=1e-15)
    assert model.composition()["C"] == {}


@pytest.mark.parametrize("i_N", [0.05, 0.12])
def test_conservation_holds_at_every_parameter_value(model, i_N):
    p = _with(model, i_N=i_N, Y=0.45)
    assert model.check_conservation(params=p, tol=1e-12) == []
    # The table at the defaults counts the biomass at 0.08 g N while the
    # ammonia coefficient supplies i_N, so N is off by 0.08 - i_N.
    stale = model.check_conservation(params=p, tol=1e-12, composition=model.composition())
    assert [(r, q) for r, q, _ in stale] == [("growth", "N")]
    assert stale[0][2] == pytest.approx(0.08 - i_N, rel=1e-12)


def test_lab_cod_leaves_out_only_the_flagged_species(model):
    lab = model.composition(electron_acceptor_cod=False)
    assert lab["NO3"] == {"N": 1.0}
    assert lab["O"] == {"COD": -1.0}  # oxygen is not flagged
    j = model.species_index["NO3"]
    assert canonical_content(model, "COD")[j] == pytest.approx(-32 / 7, rel=1e-15)
    assert canonical_content(model, "COD", electron_acceptor_cod=False)[j] == 0.0


def test_measured_nitrogen_follows_the_expression(model):
    m = measure_map(model, ("TN",))
    expected = {"S": 0.03, "X": 0.08, "NH": 1.0, "NO3": 1.0}
    assert dict(zip(model.species, m.W[:, 0], strict=True)) == pytest.approx(
        {s: expected.get(s, 0.0) for s in model.species}, rel=1e-15, abs=0
    )
    # TN moves with i_N through the biomass's content only, one for one.
    assert m.params == ("i_N",)
    slope = np.zeros(model.n_species)
    slope[model.species_index["X"]] = 1.0
    np.testing.assert_allclose(m.dW[0, :, 0], slope, rtol=1e-9, atol=1e-12)
    j = model.species_index["X"]
    assert canonical_content(model, "N", params=_with(model, i_N=0.11))[j] == 0.11


def test_a_model_with_a_declared_composition_has_measured_channels():
    # wats_sewer declares a composition on every species but has no shipped
    # table, so its COD and TN channels read the declared one.
    net = aquakin.load_model("wats_sewer")
    m = measure_map(net, ("COD", "TN"))
    comp = net.composition(electron_acceptor_cod=False)
    cod = [max(comp[s].get("COD", 0.0), 0.0) for s in net.species]
    np.testing.assert_array_equal(m.W[:, 0], cod)
    assert m.W[net.species_index["X_BH"], 1] == 0.07
    assert m.W[net.species_index["S_NO"], 1] == 1.0


def test_every_species_declares_a_composition_or_none(tmp_path):
    partial = _MODEL.replace(
        "  - {name: C, units: gC/m3, composition: {}}", "  - {name: C, units: gC/m3}"
    )
    with pytest.raises(ValueError, match=r"species \['C'\] declare no `composition:`"):
        aquakin.load_model_from_file(write_yaml(tmp_path, partial))
    # The message's advice, `composition: {}`, is the fixture's own C species.
    assert aquakin.load_model_from_file(write_yaml(tmp_path, _MODEL)).composition()["C"] == {}


def test_the_flag_needs_a_cod_to_leave_out(tmp_path):
    body = _MODEL.replace(
        "{name: C, units: gC/m3, composition: {}}",
        "{name: C, units: gC/m3, composition: {}, excluded_from_lab_cod: true}",
    )
    with pytest.raises(
        ValueError, match="sets excluded_from_lab_cod but its composition declares no COD"
    ):
        aquakin.load_model_from_file(write_yaml(tmp_path, body))


@pytest.mark.parametrize(
    ("content", "error", "match"),
    [
        ('""', ValueError, r"composition\['N'\] is an empty expression"),
        (
            "i_Q",
            KeyError,
            r"Composition of 'X' \['N'\] references identifier 'i_Q' which is not a model-level",
        ),
        (
            '"[S] * i_N"',
            ValueError,
            r"Composition of 'X' \['N'\] uses an unsupported expression element \(SpeciesNode\)",
        ),
        ('"i_N *"', ValueError, r"Failed to parse composition of 'X' \['N'\]"),
        (".inf", ValueError, r"composition\['N'\] must be finite"),
    ],
)
def test_a_bad_content_is_refused_at_load(tmp_path, content, error, match):
    body = _MODEL.replace(
        "composition: {COD: 1.0, N: i_N}", f"composition: {{COD: 1.0, N: {content}}}"
    )
    with pytest.raises(error, match=match):
        aquakin.load_model_from_file(write_yaml(tmp_path, body))


def test_auto_refuses_to_balance_on_an_expression_content(tmp_path):
    body = _MODEL.replace('NH: "0.03/Y - i_N"', "NH: auto").replace(
        "model: {name: n_toy}", "model: {name: n_toy}\nconserved_for: [N]"
    )
    with pytest.raises(
        ValueError, match=r"composition of 'X', whose N content is an expression \('i_N'\)"
    ):
        aquakin.load_model_from_file(write_yaml(tmp_path, body))
    # As the message says, the coefficient written out loads and balances.
    body = _MODEL.replace("model: {name: n_toy}", "model: {name: n_toy}\nconserved_for: [N]")
    net = aquakin.load_model_from_file(write_yaml(tmp_path, body))
    assert net.check_conservation(tol=1e-12) == []


def test_a_model_with_no_composition_has_no_content():
    # ozone_bromate declares no composition and has no shipped table.
    net = aquakin.load_model("ozone_bromate")
    with pytest.raises(
        KeyError, match="'ozone_bromate', and it declares no `composition:` on its species"
    ):
        canonical_content(net, "COD")


def test_a_table_passed_in_is_used_instead_of_the_models_own(model):
    vec = canonical_content(model, "N", composition={"X": {"N": 0.5}, "NO3": {"COD": 2.0}})
    expected = np.zeros(model.n_species)
    expected[model.species_index["X"]] = 0.5
    np.testing.assert_array_equal(vec, expected)
