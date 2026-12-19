"""The conservation checks' relative threshold (``rtol`` / ``atol``, #1489).

A residual is reported when ``|residual| > atol + rtol * scale``, ``scale``
being the largest single ``|coefficient * content|`` of the balance (the
untracked-N2 credit counted as one more term). The default 0.1% reports nothing
on a shipped model, yet catches a small leak whatever the units of its contents.
"""

import copy
import warnings

import numpy as np
import pytest

import aquakin
from aquakin.schema.loader import shipped_model_names
from aquakin.utils.balance import (
    check_conservation,
    check_nitrogen,
    conservation_findings,
    conservation_scale,
)
from tests.helpers import write_yaml

_TOY = """
model: {name: toy_yield, version: "1.0"}
parameters:
  y: {value: 1.0}
species:
  - {name: A, units: gCOD/m3, default_concentration: 1.0, composition: {COD: 1.0}}
  - {name: B, units: gCOD/m3, default_concentration: 0.0, composition: {COD: 1.0}}
reactions:
  - name: convert
    rate: "k * [A]"
    parameters: {k: {value: 1.0}}
    stoichiometry: {A: -1.0, B: y}
"""


def _with_composition():
    return [n for n in shipped_model_names() if aquakin.load_model(n).composition()]


@pytest.mark.parametrize("name", _with_composition())
def test_the_default_audit_reports_nothing_on_a_shipped_model(name):
    """At the default 0.1% no shipped model has a finding: the largest
    unacknowledged residual (ASM1's rounded 2.86 and 4.57) is about 0.03% of
    its balance. Nor does any acknowledgement go stale."""
    net = aquakin.load_model(name)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert net.check_conservation() == []
        if any("N" in content for content in net.composition().values()):
            assert net.check_nitrogen() == []


def test_the_scale_is_the_largest_single_term_and_the_credit():
    """``scale[i, q]`` is the largest ``|stoich[i, j] * content[q, j]|`` over
    the species, raised to the N2 credit where that is larger."""
    stoich = np.array([[-1.0, 0.5, 2.0], [0.0, 0.0, 0.0]])
    content = np.array([[1.0, -4.0, 0.25], [0.0, 1.0, 0.0]])
    np.testing.assert_array_equal(
        conservation_scale(stoich, content), [[2.0, 0.5], [0.0, 0.0]]
    )
    credit = np.array([[0.0, 0.75], [3.0, 0.0]])
    np.testing.assert_array_equal(
        conservation_scale(stoich, content, credit), [[2.0, 0.75], [3.0, 0.0]]
    )


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    return aquakin.load_model_from_file(write_yaml(tmp_path_factory.mktemp("toy"), _TOY))


def _at_yield(net, y):
    return net.default_parameters().at[net.param_index["y"]].set(y)


def test_a_residual_is_reported_beyond_its_share_of_the_balance(toy):
    """A -> y B loses 1 - y of the COD of a balance whose largest term is 1:
    0.05% passes the default 0.1%, 0.2% is reported, whatever ``atol``."""
    assert toy.check_conservation(params=_at_yield(toy, 0.9995)) == []
    found = toy.check_conservation(params=_at_yield(toy, 0.998))
    assert [(r, q) for r, q, _ in found] == [("convert", "COD")]
    assert found[0][2] == pytest.approx(-0.002, rel=1e-9)
    assert toy.check_conservation(params=_at_yield(toy, 0.998), rtol=0.003) == []
    assert toy.check_conservation(params=_at_yield(toy, 0.9995), rtol=0, atol=1e-4) != []


def test_the_threshold_does_not_depend_on_the_units_of_the_contents(toy):
    """The same 0.2% leak, with every content stated per 1000 units (kg in
    place of g), is reported alike, the residual scaled by 1000: an absolute
    threshold would have missed it in one of the two units."""
    p = _at_yield(toy, 0.998)
    grams = {"A": {"COD": 1.0}, "B": {"COD": 1.0}}
    kilos = {"A": {"COD": 1e-3}, "B": {"COD": 1e-3}}
    in_g = check_conservation(toy, grams, params=p)
    in_kg = check_conservation(toy, kilos, params=p)
    assert [(r, q) for r, q, _ in in_g] == [(r, q) for r, q, _ in in_kg] == [("convert", "COD")]
    assert in_kg[0][2] == pytest.approx(in_g[0][2] * 1e-3, rel=1e-9)


def test_the_nitrogen_threshold_counts_the_untracked_n2_as_a_term(asm1):
    """ASM1's anoxic growth releases its nitrate as untracked N2, a term of its
    N balance as large as the nitrate's own. Shifting heterotroph N by
    ``delta`` leaves a residual ``delta`` whose share of the balance is
    ``delta / max(largest species term, released N2)``: ``check_nitrogen`` and
    the general audit both report it below that share and not above it."""
    comp = copy.deepcopy(asm1.composition())
    delta = 1e-4
    comp["XB_H"]["N"] += delta
    p = asm1.default_parameters()
    stoich = np.asarray(asm1.compute_stoich(p))
    row = asm1.reaction_names.index("anoxic_growth_heterotrophs")
    released = -stoich[row, asm1.species_index["SNO"]]
    largest_species_term = max(
        abs(stoich[row, asm1.species_index[sp]] * content.get("N", 0.0))
        for sp, content in comp.items()
    )
    share = delta / max(largest_species_term, released)

    def nitrogen(rtol):
        return [r for r, _ in check_nitrogen(asm1, comp, rtol=rtol, nitrate="SNO")]

    def audited(rtol):
        found = conservation_findings(asm1, comp, rtol=rtol, quantities=["N"], nitrate="SNO")[0]
        return [r for r, _, _ in found]

    assert "anoxic_growth_heterotrophs" not in nitrogen(1.5 * share)
    assert "anoxic_growth_heterotrophs" not in audited(1.5 * share)
    assert "anoxic_growth_heterotrophs" in nitrogen(0.5 * share)
    assert "anoxic_growth_heterotrophs" in audited(0.5 * share)


def test_tol_is_a_deprecated_alias_for_atol(toy):
    """``tol=`` warns, from the caller's line, and is taken as ``atol``: with
    ``rtol=0`` it is the former absolute check."""
    p = _at_yield(toy, 0.9995)
    with pytest.warns(DeprecationWarning, match=r"tol= is deprecated: it is now atol=") as rec:
        old = toy.check_conservation(params=p, tol=1e-4, rtol=0)
    assert rec[0].filename == __file__
    assert old == toy.check_conservation(params=p, atol=1e-4, rtol=0) != []
    with pytest.warns(DeprecationWarning, match=r"Pass atol=, and rtol=0 for the old absolute-only check") as rec:
        assert check_conservation(toy, toy.composition(), params=p, tol=1e-4, rtol=0) == old
    assert rec[0].filename == __file__
    with pytest.warns(DeprecationWarning, match=r"tol= is deprecated") as rec:
        assert toy.check_nitrogen(composition={"A": {"N": 1.0}}, tol=1.0) == []
    assert rec[0].filename == __file__
    with pytest.warns(DeprecationWarning, match=r"tol= is deprecated") as rec:
        assert check_nitrogen(toy, {"A": {"N": 1.0}}, tol=1.0) == []
    assert rec[0].filename == __file__
    with pytest.warns(DeprecationWarning, match=r"tol= is deprecated") as rec:
        found = conservation_findings(toy, toy.composition(), params=p, tol=1e-4, rtol=0)[0]
    assert found == old
    assert rec[0].filename == __file__


_ACKNOWLEDGES_N = """
model: {name: toy_ack_n, version: "1.0"}
species:
  - {name: A, units: gCOD/m3, default_concentration: 1.0, composition: {COD: 1.0}}
  - {name: B, units: gCOD/m3, default_concentration: 0.0, composition: {COD: 1.0}}
reactions:
  - name: convert
    rate: "k * [A]"
    parameters: {k: {value: 1.0}}
    stoichiometry: {A: -1.0, B: 1.0}
    conservation_acknowledged:
      N: "acknowledges a quantity the table does not have"
"""


def test_a_table_without_nitrogen_has_no_nitrogen_findings(asm1, tmp_path):
    """With no ``N`` in the table there is no nitrogen balance: no residual
    (not even the untracked-N2 credit), no finding, and an acknowledgement of
    nitrogen is stale."""
    from aquakin.utils.balance import ConservationAcknowledgementWarning, nitrogen_residuals

    cod_only = {sp: {"COD": c["COD"]} for sp, c in asm1.composition().items() if "COD" in c}
    names, residual = nitrogen_residuals(asm1, cod_only, nitrate="SNO")
    assert names == list(asm1.reaction_names)
    np.testing.assert_array_equal(residual, 0.0)
    assert check_nitrogen(asm1, cod_only, nitrate="SNO") == []

    net = aquakin.load_model_from_file(write_yaml(tmp_path, _ACKNOWLEDGES_N))
    with pytest.warns(
        ConservationAcknowledgementWarning, match=r"the composition has no quantity 'N'"
    ):
        assert net.check_nitrogen() == []
