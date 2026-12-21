"""``conservation_acknowledged:``: a reaction's written reason for not
conserving a quantity hides that finding from the conservation audit, shows it
on request, and is reported when it acknowledges nothing."""

import warnings

import pytest

import aquakin
from aquakin import ConservationAcknowledgementWarning
from aquakin.plant.model_check import check_model
from tests.golden_numbers import shipped_model_names
from tests.helpers import write_yaml

# A -> 0.5 B loses half the COD of A; C -> D loses all of C's nitrogen; E -> F
# conserves both. Each reaction's acknowledgements are appended by the test.
_BODY = """
model:
  name: leaky
species:
  - {name: A, units: g_COD/m3, phase: soluble, composition: {COD: 1.0, N: 0.0}}
  - {name: B, units: g_COD/m3, phase: soluble, composition: {COD: 1.0, N: 0.0}}
  - {name: C, units: g_N/m3, phase: soluble, composition: {COD: 0.0, N: 1.0}}
  - {name: D, units: g_COD/m3, phase: soluble, composition: {COD: 0.0, N: 0.0}}
  - {name: E, units: g_COD/m3, phase: soluble, composition: {COD: 1.0, N: 0.0}}
  - {name: F, units: g_COD/m3, phase: soluble, composition: {COD: 1.0, N: 0.0}}
conditions: []
reactions:
  - name: half_lost
    rate: "k * [A]"
    parameters: {k: {value: 0.1, units: 1/d}}
    stoichiometry: {A: -1, B: 0.5}
    {half_lost}
  - name: n_lost
    rate: "k * [C]"
    parameters: {k: {value: 0.1, units: 1/d}}
    stoichiometry: {C: -1, D: 1}
    {n_lost}
  - name: balanced
    rate: "k * [E]"
    parameters: {k: {value: 0.1, units: 1/d}}
    stoichiometry: {E: -1, F: 1}
    {balanced}
"""


def _write(tmp_path, half_lost="", n_lost="", balanced="", name="net.yaml"):
    text = (
        _BODY.replace("{half_lost}", half_lost)
        .replace("{n_lost}", n_lost)
        .replace("{balanced}", balanced)
    )
    path = tmp_path / name
    path.write_text(text)
    return path


_ACK_COD = 'conservation_acknowledged: {COD: "the rest leaves as a gas"}'
_ACK_N = 'conservation_acknowledged: {N: "the nitrogen is stripped"}'


def test_an_acknowledged_finding_is_hidden_by_default_and_shown_on_request(tmp_path):
    net = aquakin.load_model_from_file(str(_write(tmp_path, half_lost=_ACK_COD)))
    assert net.conservation_acknowledged == {"half_lost": {"COD": "the rest leaves as a gas"}}
    # the unacknowledged nitrogen loss is still found
    assert net.check_conservation() == [("n_lost", "N", -1.0)]
    assert net.check_conservation(include_acknowledged=True) == [
        ("half_lost", "COD", -0.5),
        ("n_lost", "N", -1.0),
    ]


def test_without_the_acknowledgement_the_same_finding_is_reported(tmp_path):
    net = aquakin.load_model_from_file(str(_write(tmp_path)))
    assert net.conservation_acknowledged == {}
    assert net.check_conservation() == [("half_lost", "COD", -0.5), ("n_lost", "N", -1.0)]


def test_check_nitrogen_hides_a_reaction_that_acknowledges_nitrogen(tmp_path):
    net = aquakin.load_model_from_file(str(_write(tmp_path, n_lost=_ACK_N)))
    assert net.check_nitrogen() == []
    assert net.check_nitrogen(include_acknowledged=True) == [("n_lost", -1.0)]
    # an acknowledgement of another quantity hides nothing from the nitrogen
    # check, which audits nitrogen alone and so says nothing about it
    net = aquakin.load_model_from_file(str(_write(tmp_path, n_lost=_ACK_COD, name="cod.yaml")))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConservationAcknowledgementWarning)
        assert net.check_nitrogen() == [("n_lost", -1.0)]


def test_an_empty_reason_acknowledges_nothing(tmp_path):
    net = aquakin.load_model_from_file(
        str(_write(tmp_path, half_lost='conservation_acknowledged: {COD: ""}'))
    )
    assert net.conservation_acknowledged == {}
    assert ("half_lost", "COD", -0.5) in net.check_conservation()


def test_an_acknowledgement_of_a_conserved_quantity_is_reported_stale(tmp_path):
    net = aquakin.load_model_from_file(str(_write(tmp_path, balanced=_ACK_COD)))
    with pytest.warns(
        ConservationAcknowledgementWarning,
        match=r"balanced: conservation_acknowledged COD acknowledges nothing: the reaction conserves COD",
    ):
        assert net.check_conservation() == [("half_lost", "COD", -0.5), ("n_lost", "N", -1.0)]


def test_an_acknowledgement_of_an_unknown_quantity_is_reported_stale(tmp_path):
    net = aquakin.load_model_from_file(
        str(_write(tmp_path, half_lost='conservation_acknowledged: {cod: "lower case"}'))
    )
    with pytest.warns(
        ConservationAcknowledgementWarning,
        match=r"the composition has no quantity 'cod' \(it has \['COD', 'N'\]\)",
    ):
        findings = net.check_conservation()
    # the misspelt acknowledgement hides nothing
    assert ("half_lost", "COD", -0.5) in findings


def test_following_the_stale_warning_silences_it(tmp_path):
    """The warning says to correct the quantity's name; doing so hides the
    finding and warns no more."""
    net = aquakin.load_model_from_file(
        str(_write(tmp_path, half_lost='conservation_acknowledged: {cod: "a gas"}'))
    )
    with pytest.warns(ConservationAcknowledgementWarning, match="correct the quantity's name"):
        net.check_conservation()
    fixed = aquakin.load_model_from_file(
        str(_write(tmp_path, half_lost='conservation_acknowledged: {COD: "a gas"}', name="fixed.yaml"))
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConservationAcknowledgementWarning)
        assert fixed.check_conservation() == [("n_lost", "N", -1.0)]


def test_a_derived_model_inherits_an_acknowledgement_and_can_drop_it(tmp_path):
    _write(tmp_path, half_lost=_ACK_COD, name="base.yaml")
    inherits = write_yaml(
        tmp_path,
        f"""
        model: {{name: inherits, extends: {tmp_path / "base.yaml"}}}
        """,
    )
    assert aquakin.load_model_from_file(str(inherits)).conservation_acknowledged == {
        "half_lost": {"COD": "the rest leaves as a gas"}
    }
    dropped = tmp_path / "dropped.yaml"
    dropped.write_text(
        f"model: {{name: dropped, extends: {tmp_path / 'base.yaml'}}}\n"
        "reactions:\n"
        "  - name: half_lost\n"
        '    conservation_acknowledged: {COD: ""}\n'
    )
    net = aquakin.load_model_from_file(str(dropped))
    assert net.conservation_acknowledged == {}
    assert ("half_lost", "COD", -0.5) in net.check_conservation()


def test_check_model_reports_acknowledged_findings_apart_and_stale_ones_as_findings(tmp_path):
    reply = check_model(path=_write(tmp_path, half_lost=_ACK_COD, n_lost=_ACK_N))
    assert reply["ok"]
    conservation = reply["conservation"]
    assert conservation["findings"] == []
    assert conservation["acknowledged"] == [
        {"reaction": "half_lost", "quantity": "COD", "imbalance": -0.5, "reason": "the rest leaves as a gas"},
        {"reaction": "n_lost", "quantity": "N", "imbalance": -1.0, "reason": "the nitrogen is stripped"},
    ]
    stale = check_model(path=_write(tmp_path, balanced=_ACK_COD, name="stale.yaml"))
    assert not stale["ok"]
    messages = [f["message"] for f in stale["conservation"]["findings"]]
    assert "balanced: conservation_acknowledged COD acknowledges nothing: remove it" in messages
    unknown = check_model(path=_write(tmp_path, balanced=_ACK_COD.replace("COD", "P"), name="unknown.yaml"))
    assert (
        "balanced: conservation_acknowledged P acknowledges nothing: remove it "
        "(the model has no quantity 'P')"
    ) in [f["message"] for f in unknown["conservation"]["findings"]]


def test_adm1_acknowledges_its_headspace_rows_and_otherwise_conserves():
    reply = check_model("adm1")
    assert reply["ok"] and reply["conservation"]["findings"] == []
    held = {(a["reaction"], a["quantity"]): a["imbalance"] for a in reply["conservation"]["acknowledged"]}
    assert set(held) == {
        ("transfer_h2", "COD"),
        ("transfer_ch4", "COD"),
        ("transfer_ch4", "C"),
        ("transfer_co2", "C"),
        ("gas_outflow_h2", "COD"),
        ("gas_outflow_ch4", "COD"),
        ("gas_outflow_ch4", "C"),
        ("gas_outflow_co2", "C"),
    }
    # the gas outflow removes one unit of headspace COD per unit rate, and one
    # kmol of headspace CO2 carbon, 12 g C per mol in ADM1's declared contents
    assert held[("gas_outflow_h2", "COD")] == pytest.approx(-1.0, rel=1e-12)
    assert held[("gas_outflow_co2", "C")] == pytest.approx(-12.0, rel=1e-12)


def test_shipped_acknowledgements_are_pinned():
    """Acknowledging a pair hides its finding, so the shipped set is pinned
    here: adding one is a deliberate, reviewed change. Each names a reaction of
    its model and gives a reason."""
    acknowledged = {}
    for name in shipped_model_names():
        net = aquakin.load_model(name)
        for reaction, entries in net.conservation_acknowledged.items():
            assert reaction in net.reaction_names
            assert all(reason.strip() for reason in entries.values())
            acknowledged.setdefault(name, set()).update((reaction, q) for q in entries)
    assert acknowledged == {
        "adm1": {
            ("transfer_h2", "COD"),
            ("transfer_ch4", "COD"),
            ("transfer_ch4", "C"),
            ("transfer_co2", "C"),
            ("gas_outflow_h2", "COD"),
            ("gas_outflow_ch4", "COD"),
            ("gas_outflow_ch4", "C"),
            ("gas_outflow_co2", "C"),
        },
        "wats_sewer": {
            ("sulfide_chemoxidation_bulk", "COD"),
            ("sulfide_biooxidation_bulk", "COD"),
            ("sulfide_oxidation_biofilm", "COD"),
        },
    }
