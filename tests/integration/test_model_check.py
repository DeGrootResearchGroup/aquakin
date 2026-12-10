"""``check_model``: a whole model's load errors, unit audit and conservation audit
as plain data, for the editor's worker and the assistant's tool."""

import pytest

from aquakin.plant.model_check import check_model
from aquakin.plant.spec import SpecError

# Two species in different currencies, so adding them is a unit finding; a
# second reaction makes the same mistake but acknowledges it.
_CURRENCIES = """
model:
  name: currencies
  description: "a rate that adds COD to N"
species:
  - {name: A, units: g_COD/m3, default_concentration: 1.0}
  - {name: B, units: g_N/m3, default_concentration: 1.0}
conditions: []
reactions:
  - name: mixed
    rate: "k * ([A] + [B])"
    parameters: {k: {value: 0.1, units: 1/d}}
    stoichiometry: {A: -1}
  - name: mixed_on_purpose
    rate: "k * ([A] + [B])"
    parameters: {k: {value: 0.1, units: 1/d}}
    stoichiometry: {A: -1}
    units_acknowledged: "a lumped test rate"
"""


def test_a_shipped_model_that_conserves_passes():
    reply = check_model("asm2d")
    assert reply["ok"] and reply["errors"] == []
    assert reply["units"] == [] and reply["units_acknowledged"] == []
    conservation = reply["conservation"]
    assert conservation["checked"] and conservation["findings"] == []
    assert conservation["quantities"] == ["COD", "N", "P"]


def test_a_model_that_tracks_n2_is_not_flagged_for_denitrifying():
    """ASM3 tracks N2 as a state, so its anoxic reactions conserve nitrogen."""
    assert check_model("asm3")["conservation"]["findings"] == []


def test_an_injected_stoichiometric_error_is_named_with_its_imbalance(tmp_path):
    """Doubling the autotrophs' 1/Y_A ammonium uptake loses 1/Y_A = 4.17 g N
    per unit of rate, found by the nitrogen balance and reported once."""
    path = tmp_path / "broken.yaml"
    path.write_text(
        "model: {name: broken, extends: asm1}\n"
        "reactions:\n"
        "  - name: aerobic_growth_autotrophs\n"
        '    stoichiometry: {SNH: "-(i_XB + 2 / Y_A)"}\n'
    )
    reply = check_model(path=path)
    assert not reply["ok"] and reply["errors"] == []
    findings = [f for f in reply["conservation"]["findings"] if f["quantity"] == "N"]
    assert [f["reaction"] for f in findings] == ["aerobic_growth_autotrophs"]
    assert findings[0]["imbalance"] == pytest.approx(-1 / 0.24, rel=1e-9)
    assert findings[0]["message"] == (
        "aerobic_growth_autotrophs: N not conserved (imbalance -4.17 per unit rate)"
    )
    # ASM1's own COD finding (anoxic growth does not track N2) is still there
    assert [f["reaction"] for f in reply["conservation"]["findings"] if f["quantity"] == "COD"] == [
        "anoxic_growth_heterotrophs"
    ]


def test_a_model_that_does_not_load_reports_by_field_and_stops(tmp_path):
    path = tmp_path / "unknown.yaml"
    path.write_text(_CURRENCIES.replace("k * ([A] + [B])", "k2 * [A]", 1))
    reply = check_model(path=path)
    assert reply["ok"] is False and set(reply) == {"ok", "errors"}
    (error,) = reply["errors"]
    assert error["field"] == "model" and "k2" in error["error"]


def test_a_field_the_schema_refuses_is_named(tmp_path):
    path = tmp_path / "negative.yaml"
    path.write_text(
        _CURRENCIES.replace(
            "default_concentration: 1.0}\n  - {name: B",
            "default_concentration: -1.0}\n  - {name: B",
            1,
        )
    )
    (error,) = check_model(path=path)["errors"]
    assert error["field"] == "species.0.default_concentration"


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("model: [unclosed", "Failed to parse YAML"),
        ("model: {name: m, extends: no_such_model}\n", "no_such_model"),
    ],
)
def test_text_that_does_not_parse_or_extend_is_an_error_of_the_model(tmp_path, text, said):
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    (error,) = check_model(path=path)["errors"]
    assert error["field"] == "model" and said in error["error"]


def test_unit_findings_and_acknowledged_reactions_are_reported_apart(tmp_path):
    path = tmp_path / "currencies.yaml"
    path.write_text(_CURRENCIES)
    reply = check_model(path=path)
    assert not reply["ok"]
    assert [f["reaction"] for f in reply["units"]] == ["mixed"]
    finding = reply["units"][0]
    assert finding["message"] == f"mixed: {finding['location']}: {finding['detail']}"
    (held,) = reply["units_acknowledged"]
    assert held["reaction"] == "mixed_on_purpose" and held["reason"] == "a lumped test rate"
    assert held["findings"] == [f"{finding['location']}: {finding['detail']}"]


def test_a_declared_composition_is_balanced_for_the_quantities_it_names(tmp_path):
    """A model's own ``composition:`` without nitrogen is balanced for what it
    declares: A -> 0.5 B loses half the COD of A, so the reaction is flagged
    for COD with imbalance -0.5, and nothing is said about N."""
    path = tmp_path / "cod_only.yaml"
    path.write_text(
        _CURRENCIES.split("reactions:")[0]
        .replace("units: g_N/m3", "units: g_COD/m3")
        .replace(
            "default_concentration: 1.0}", "default_concentration: 1.0, composition: {COD: 1.0}}"
        )
        + "reactions:\n"
        "  - name: half_lost\n"
        '    rate: "k * [A]"\n'
        "    parameters: {k: {value: 0.1, units: 1/d}}\n"
        "    stoichiometry: {A: -1, B: 0.5}\n"
    )
    conservation = check_model(path=path)["conservation"]
    assert conservation["quantities"] == ["COD"]
    assert conservation["findings"] == [
        {
            "reaction": "half_lost",
            "quantity": "COD",
            "imbalance": -0.5,
            "message": "half_lost: COD not conserved (imbalance -0.5 per unit rate)",
        }
    ]


def test_a_model_without_composition_is_not_checked_rather_than_passed():
    reply = check_model("ozone_bromate")
    assert reply["conservation"] == {
        "checked": False,
        "reason": (
            "the model declares no composition (a `composition:` per species), "
            "and aquakin has no table for it, so conservation is not checked"
        ),
    }
    assert reply["ok"]


def test_what_to_check_must_be_named_once(tmp_path):
    with pytest.raises(ValueError, match="either the name of a shipped model or the path"):
        check_model()
    with pytest.raises(ValueError, match="either the name"):
        check_model("asm1", path=tmp_path / "m.yaml")
    with pytest.raises(SpecError, match="does not exist"):
        check_model(path=tmp_path / "missing.yaml")
    with pytest.raises(FileNotFoundError, match="not found"):
        check_model("no_such_model")
