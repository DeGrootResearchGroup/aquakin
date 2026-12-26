"""First-class per-species composition metadata + the conservation-check API.

A model may declare each species' content of the conserved quantities
(``COD`` / ``N`` / ``P`` / ``S`` / ``Fe`` / ...) in a ``species[].composition``
block. ``CompiledModel`` carries it as :attr:`species_composition`, exposes it
through :meth:`composition`, and dots it against the stoichiometry in
:meth:`check_conservation` / :meth:`check_nitrogen`. These tests pin:

- the schema parses ``composition:`` and rejects a non-finite / unnamed entry;
- the compiled model carries it and ``composition()`` returns it verbatim;
- ``check_conservation`` flags a deliberately broken coefficient and passes a
  balanced one, and raises a clear error when no composition is available;
- the shipped ASM models declare theirs; ADM1's is built from its parameters;
  a flattened copy of a shipped model that declares none borrows that model's
  table, evaluated at its own parameters;
- ``extends:`` inherits a base species' composition.
"""

import textwrap
import warnings

import numpy as np
import pytest

import aquakin


def _write(tmp_path, body: str, name="net.yaml"):
    p = tmp_path / name
    p.write_text(textwrap.dedent(body))
    return p


# A minimal balanced redox toy: S_S + (1/Y) O2 -> X (the O2 demand closes the COD
# balance exactly for the chosen yield). COD content: organic = 1, oxygen = -1.
_TOY = """
model: {{name: toy_balance, version: "1.0"}}
species:
  - {{name: S_S, units: gCOD/m3, default_concentration: 1.0, composition: {{COD: 1.0}}}}
  - {{name: S_O, units: gO2/m3, default_concentration: 8.0, composition: {{COD: -1.0}}}}
  - {{name: X,   units: gCOD/m3, default_concentration: 1.0, composition: {{COD: 1.0}}}}
reactions:
  - name: growth
    rate: "mu * [S_S] * [X]"
    parameters: {{mu: {{value: 1.0}}}}
    stoichiometry: {{S_S: -2.0, S_O: {o2}, X: 1.0}}
"""


def test_schema_parses_and_model_carries_composition(tmp_path):
    net = aquakin.load_model_from_file(_write(tmp_path, _TOY.format(o2=-1.0)))
    assert net.species_composition["S_O"] == {"COD": -1.0}
    comp = net.composition()
    assert comp["S_S"] == {"COD": 1.0}
    assert comp["S_O"] == {"COD": -1.0}
    # composition() returns copies, not the internal dicts.
    comp["S_S"]["COD"] = 999.0
    assert net.species_composition["S_S"]["COD"] == 1.0


def test_check_conservation_passes_balanced_flags_broken(tmp_path):
    # S_S -2, X +1 -> 1 gCOD destroyed, so the O2 demand must be -1 to close COD.
    ok = aquakin.load_model_from_file(_write(tmp_path, _TOY.format(o2=-1.0)))
    assert ok.check_conservation(atol=1e-6, rtol=0) == []
    # A wrong O2 coefficient breaks the COD balance and is flagged.
    bad = aquakin.load_model_from_file(_write(tmp_path, _TOY.format(o2=-0.5), name="bad.yaml"))
    viol = bad.check_conservation(atol=1e-6, rtol=0)
    assert [(r, q) for r, q, _ in viol] == [("growth", "COD")]
    assert abs(viol[0][2]) == pytest.approx(0.5, abs=1e-9)


def test_check_conservation_without_metadata_raises(tmp_path):
    # ozone_bromate declares no composition and has no shipped role-based table.
    net = aquakin.load_model("ozone_bromate")
    assert net.species_composition == {}
    assert net.composition() == {}
    with pytest.raises(ValueError, match="no composition metadata"):
        net.check_conservation()


def test_a_flattened_copy_without_composition_borrows_the_shipped_table(tmp_path):
    """A model file with a shipped model's species that declares no composition
    and extends nothing (a frozen study's flattened copy, written before the
    ASM files declared theirs) borrows that model's table, evaluated at its own
    parameters, in both COD conventions."""
    import yaml

    from aquakin.schema.loader import shipped_model_data
    from aquakin.utils.composition import composition_base, nitrogen_forms

    data = shipped_model_data("asm1")
    data["model"] = {**data["model"], "name": "asm1_snapshot"}
    data["species"] = [
        {
            k: v
            for k, v in sp.items()
            if k not in ("composition", "excluded_from_lab_cod", "nitrogen_form")
        }
        for sp in data["species"]
    ]
    copy = aquakin.load_model_from_file(_write(tmp_path, yaml.safe_dump(data)))
    asm1 = aquakin.load_model("asm1")
    assert copy.species_composition == {}  # none declared in the copy
    assert composition_base(copy) == "asm1"
    p = np.asarray(copy.default_parameters(), dtype=float).copy()
    p[copy.param_index["i_XB"]] = 0.1
    q = np.asarray(asm1.default_parameters(), dtype=float).copy()
    q[asm1.param_index["i_XB"]] = 0.1
    for eac in (True, False):
        assert copy.composition(params=p, electron_acceptor_cod=eac) == asm1.composition(
            params=q, electron_acceptor_cod=eac
        )
    assert copy.composition(params=p)["XB_H"] == {"COD": 1.0, "N": 0.1}
    assert copy.check_conservation() == asm1.check_conservation()
    # ... and the nitrogen forms its species declare, which no species of the copy does.
    assert nitrogen_forms(copy) == {"SNO": "oxidized"}


def test_shipped_table_follows_the_phosphorus_content_of_ss():
    """The fermentable-substrate pool ``SS`` carries ``iP_SS`` of phosphorus,
    as ``SF`` / ``SI`` / ``XS`` carry theirs, so asm3_biop's hydrolysis and
    storage reactions (whose PO4 coefficients read ``iP_SS``) still conserve P
    once the parameter leaves its default of zero."""
    net = aquakin.load_model("asm3_biop")
    p = np.asarray(net.default_parameters(), dtype=float).copy()
    p[net.param_index["iP_SS"]] = 1e-9  # the top of its declared bounds
    assert net.composition(params=p)["SS"]["P"] == 1e-9
    assert net.check_conservation(params=p, quantities=["P"], atol=1e-15, rtol=0) == []


@pytest.mark.parametrize(
    "name",
    [
        "asm1",
        "asm1_ammonia_limitation",
        "asm2d",
        "asm2d_tud",
        "asm3",
        "asm3_biop",
        "asm3_2step",
        "asm3_2step_n2o",
        "asm3_2step_anammox",
        "asm3_2step_comammox",
        "adm1",
    ],
)
def test_shipped_composition_table_warns_for_no_species(recwarn, name):
    """Every shipped species is covered by a role (or the known-inert set), so
    the shipped table must not warn -- the guarantee the unmapped-species warning
    depends on to stay signal, not noise."""
    aquakin.load_model(name).composition()
    unmapped = [w for w in recwarn.list if "not recognised" in str(w.message)]
    assert not unmapped, [str(w.message) for w in unmapped]


_ASM1_WITHOUT_NITRIFIERS = """
model: {name: asm1_without_nitrifiers, extends: asm1}
remove:
  populations: [A]
"""


def test_the_declared_composition_does_not_follow_the_populations(tmp_path):
    """The table is declared per species, not read from the ``populations:``
    block: with the nitrifier population removed, ``XB_A`` keeps the biomass
    content it declares, and nothing warns."""
    net = aquakin.load_model_from_file(_write(tmp_path, _ASM1_WITHOUT_NITRIFIERS))
    i_xb = float(net.default_parameters()[net.param_index["i_XB"]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        comp = net.composition()
    assert comp["XB_A"] == {"COD": 1.0, "N": i_xb}
    assert comp["XB_H"] == {"COD": 1.0, "N": i_xb}


@pytest.fixture(scope="module")
def renamed_adm1():
    """ADM1 with every species renamed, and the new name of each."""
    from aquakin.schema.loader import shipped_model_data
    from tests.model_variants import compiled, renamed_species, with_renamed_species

    data = shipped_model_data("adm1")
    return compiled(with_renamed_species(data)), renamed_species(data)


def test_a_declared_biomass_of_any_name_gets_the_biomass_content(renamed_adm1):
    """ADM1 declares its composition, so a biomass, a substrate and a dissolved
    gas keep their contents whatever they are called (#1614: the table was
    built in code from ADM1's species names, and a renamed ADM1 had none)."""
    renamed, renames = renamed_adm1
    shipped = aquakin.load_model("adm1")
    comp, base = renamed.composition(), shipped.composition()
    for old, new in renames.items():
        assert comp[new] == base[old]
    assert comp[renames["X_su"]]["N"] == 14 * float(
        shipped.default_parameters()[shipped.param_index["N_bac"]]
    )


def test_a_renamed_adm1_measures_what_adm1_measures(renamed_adm1):
    """The COD, TKN and TN channels of a renamed ADM1 weigh each species as
    ADM1's do, dissolved methane left out of COD by its declared
    ``dissolved_gas``, not its name."""
    from aquakin.plant.measures import measure_map

    renamed, renames = renamed_adm1
    shipped = aquakin.load_model("adm1")
    channels = ("COD", "TKN", "TN")
    got, want = measure_map(renamed, channels).W, measure_map(shipped, channels).W
    np.testing.assert_array_equal(got, want)
    assert got[renamed.species_index[renames["S_ch4"]], 0] == 0.0
    assert got[renamed.species_index[renames["S_su"]], 0] == 1000.0


def test_stores_carry_cod_and_polyphosphate_carries_phosphorus():
    """asm2d's PAOs store PHA and polyphosphate: the PHA store carries COD only,
    the polyphosphate store phosphorus only."""
    comp = aquakin.load_model("asm2d").composition()
    assert comp["XPHA"] == {"COD": 1.0}
    assert comp["XPP"] == {"P": 1.0}


def test_the_adm1_table_carries_carbon_from_the_model_parameters():
    """ADM1's contents are grams per gram or per mole of each species' own
    measure: its carbon is 12 times its ``C_*`` parameters (kmol C / kg COD;
    the seven biomass species ``C_bac``, headspace CH4 ``C_ch4``), inorganic
    carbon in liquid and headspace 12 g C per mol, and hydrogen, ammonia and
    the strong ions carry none. The table follows a parameter vector moved off
    the defaults."""
    net = aquakin.load_model("adm1")
    p = net.default_parameters()
    comp = net.composition()
    assert comp["S_IC"] == comp["S_gas_co2"] == {"C": 12.0}
    assert comp["S_IN"] == {"N": 14.0}
    assert comp["X_c"] == pytest.approx({"COD": 1.0, "N": 14 * 0.00268571, "C": 12 * 0.02786},
                                        rel=1e-15)
    assert comp["S_gas_ch4"] == comp["S_ch4"] == {"COD": 1.0, "C": 12 * 0.0156}
    assert comp["S_I"]["C"] == comp["X_I"]["C"] == 12 * 0.03
    for g in ("su", "aa", "fa", "c4", "pro", "ac", "h2"):
        assert comp[f"X_{g}"]["C"] == 12 * 0.0313
    for sp in ("S_h2", "S_gas_h2", "S_IN", "S_cat", "S_an"):
        assert "C" not in comp[sp]
    moved = net.composition(params=p.at[net.param_index["C_bac"]].set(0.04))
    assert moved["X_ac"]["C"] == pytest.approx(12 * 0.04, rel=1e-12)
    assert moved["X_c"]["C"] == pytest.approx(12 * 0.02786, rel=1e-12)


def test_unmapped_adm1_species_is_refused(tmp_path):
    """A species added to ADM1 without a composition is refused at load (the
    code table it replaced only warned, and counted the species as inert)."""
    body = aquakin.schema.loader.shipped_model_text("adm1").replace(
        "\nspecies:\n", "\nspecies:\n  - {name: X_NEW, units: kgCOD/m3, phase: particulate}\n", 1
    )
    with pytest.raises(ValueError, match=r"species \['X_NEW'\] declare no `composition:`"):
        aquakin.load_model_from_file(_write(tmp_path, body, "adm1_new.yaml"))


def test_composition_rejects_non_finite(tmp_path):
    body = _TOY.format(o2=-1.0).replace("composition: {COD: -1.0}", "composition: {COD: .inf}")
    with pytest.raises(ValueError, match="must be finite"):
        aquakin.load_model_from_file(_write(tmp_path, body))


def test_extends_inherits_base_composition(tmp_path):
    base = _write(tmp_path, _TOY.format(o2=-1.0), name="base.yaml")
    # A derived model that overrides only the rate keeps the base composition.
    derived = _write(
        tmp_path,
        f"""
        model: {{name: toy_child, extends: {base}}}
        reactions:
          - name: growth
            rate: "mu * [S_S]"
        """,
        name="child.yaml",
    )
    child = aquakin.load_model_from_file(derived)
    assert child.composition()["S_O"] == {"COD": -1.0}
    assert child.check_conservation(atol=1e-6, rtol=0) == []


@pytest.mark.parametrize(
    ("name", "nitrate"), [("asm1", "SNO"), ("asm2d", "SNO3"), ("asm3", "SNOX")]
)
def test_check_nitrogen_auto_detects_nitrate_species(name, nitrate):
    """The default nitrate species is detected from the model, so ASM models
    (which name it SNO / SNO3 / SNOX) get the denitrification N2 credit without
    passing nitrate= explicitly."""
    from aquakin.utils.balance import resolve_nitrate_species

    net = aquakin.load_model(name)
    assert resolve_nitrate_species(net, None) == nitrate
    assert net.check_nitrogen() == net.check_nitrogen(nitrate=nitrate)


def test_check_nitrogen_asm1_default_has_no_false_violations():
    assert aquakin.load_model("asm1").check_nitrogen() == []


@pytest.mark.parametrize(
    "name", ["asm2d", "asm2d_tud", "asm3", "asm3_2step", "asm3_2step_n2o", "asm3_biop"]
)
def test_check_nitrogen_does_not_credit_a_tracked_dinitrogen_twice(name):
    """A model that tracks N2 as a state already balances the nitrate it
    reduces with the N2 it produces, so ``check_nitrogen`` gives no gas credit
    on top: it finds what the plain N balance finds (nothing, on these models),
    where crediting the nitrate a second time flagged every anoxic reaction."""
    from aquakin.utils.balance import nitrogen_residuals, tracked_nitrogen_gases

    net = aquakin.load_model(name)
    assert "SN2" in tracked_nitrogen_gases(net)
    assert net.check_conservation(quantities=["N"]) == []
    assert net.check_nitrogen() == []
    _, residual = nitrogen_residuals(net, net.composition())
    from aquakin.utils.balance import conservation_residuals

    _, _, plain = conservation_residuals(net, net.composition())
    n = sorted({q for c in net.composition().values() for q in c}).index("N")
    np.testing.assert_allclose(residual, plain[:, n], rtol=0, atol=1e-12)


def test_check_nitrogen_credits_the_nitrate_when_dinitrogen_is_not_a_state():
    """Without an N2 state (ASM1) the nitrate reduced leaves as untracked gas,
    so the plain N balance flags anoxic growth, and ``check_nitrogen`` and
    ``check_conservation`` both credit it."""
    from aquakin.utils.balance import conservation_residuals, tracked_nitrogen_gases

    net = aquakin.load_model("asm1")
    assert tracked_nitrogen_gases(net) == []
    names, quantities, plain = conservation_residuals(net, net.composition())
    n = quantities.index("N")
    assert [r for r, v in zip(names, plain[:, n], strict=True) if abs(v) > 1e-2] == [
        "anoxic_growth_heterotrophs"
    ]
    assert [r for r, q, _ in net.check_conservation() if q == "N"] == []
    assert net.check_nitrogen() == []


def test_check_nitrogen_unknown_nitrate_species_raises():
    net = aquakin.load_model("asm1")
    with pytest.raises(ValueError, match="not a species"):
        net.check_nitrogen(nitrate="S_NO")


def test_nitrogen_residuals_without_a_nitrate_species(simple_model):
    """A model with no nitrate species gets no denitrification credit: the
    residual is the plain stoichiometric N balance."""
    from aquakin.utils.balance import nitrogen_residuals, resolve_nitrate_species

    assert resolve_nitrate_species(simple_model, None) is None
    names, residual = nitrogen_residuals(simple_model, {"A": {"N": 1.0}, "B": {"N": 0.5}})
    assert names == ["A_to_B"]
    np.testing.assert_allclose(residual, [-0.5])


_DISSOLVED_GAS = """
model: {{name: toy_methane, version: "1.0"}}
species:
  - {{name: S_ac, units: g/m3, phase: soluble, composition: {{COD: 1.0}}}}
  - {{name: methane, units: g/m3, phase: {phase}, composition: {composition}{flag}}}
parameters:
  k: {{value: 1.0}}
reactions:
  - name: methanogenesis
    rate: "k * [S_ac]"
    stoichiometry: {{S_ac: -1, methane: 1}}
"""


@pytest.mark.parametrize(("flag", "counted"), [(", dissolved_gas: true", 0.0), ("", 1.0)])
def test_measured_cod_leaves_out_a_species_declared_dissolved_gas(tmp_path, flag, counted):
    """A dissolved gas is left out of measured COD because it says so, whatever
    its name (#1614: only ``S_h2``, ``S_ch4``, ``SH2`` and ``SCH4`` were)."""
    from aquakin.plant.measures import measure_map
    from aquakin.utils.composition import dissolved_gases

    body = _DISSOLVED_GAS.format(phase="soluble", composition="{COD: 1.0}", flag=flag)
    net = aquakin.load_model_from_file(_write(tmp_path, body))
    assert dissolved_gases(net) == (frozenset({"methane"}) if flag else frozenset())
    np.testing.assert_array_equal(measure_map(net, ("COD",)).W[:, 0], [1.0, counted])


@pytest.mark.parametrize(
    ("phase", "composition", "match"),
    [
        ("soluble", "null", "sets dissolved_gas but declares no composition"),
        ("gas", "{COD: 1.0}", "sets dissolved_gas but is in the gas phase"),
    ],
)
def test_dissolved_gas_needs_a_composition_and_the_liquid(tmp_path, phase, composition, match):
    body = _DISSOLVED_GAS.format(phase=phase, composition=composition, flag=", dissolved_gas: true")
    with pytest.raises(ValueError, match=match):
        aquakin.load_model_from_file(_write(tmp_path, body))


@pytest.fixture(scope="module", params=[("asm1", "SNO"), ("wats_sewer", "S_NO")], ids=str)
def renamed_nitrate(request):
    """``(shipped model, its nitrate's new name, the model with every species renamed)``."""
    from aquakin.schema.loader import shipped_model_data
    from tests.model_variants import compiled, renamed_species, with_renamed_species

    name, old = request.param
    data = shipped_model_data(name)
    renamed = compiled(with_renamed_species(data))
    return aquakin.load_model(name), renamed_species(data)[old], renamed


def test_a_renamed_nitrate_keeps_its_dinitrogen_credit(renamed_nitrate):
    """The nitrate is the species declared ``nitrogen_form: oxidized``, not one
    of a list of names: renaming it changes neither the N2 credit nor the
    audit (#1612; a name list left a nitrate of another name uncredited, so
    ASM1's anoxic growth broke COD and N)."""
    from aquakin.utils.balance import dinitrogen_credit, resolve_nitrate_species

    shipped, nitrate, renamed = renamed_nitrate
    assert resolve_nitrate_species(renamed, None) == nitrate
    credits = []
    for net in (shipped, renamed):
        stoich = np.asarray(net.compute_stoich(net.default_parameters()))
        credits.append(dinitrogen_credit(net, net.composition(), stoich, ["COD", "N"]))
    assert np.abs(credits[0]).max() > 0.0
    np.testing.assert_array_equal(credits[1], credits[0])
    assert renamed.check_conservation() == shipped.check_conservation() == []
    assert renamed.check_nitrogen() == shipped.check_nitrogen() == []


@pytest.mark.parametrize(
    ("units", "n_content", "per_g_n"),
    [("g_N/m3", 1.0, 1.0), ("g/m3", 14 / 62, 62 / 14), ("mol/m3", 14.0, 1 / 14), ("kmol/m3", 14.0, 1e-3 / 14)],
)
@pytest.mark.parametrize("nitrate_cod", [-64 / 14, -40 / 14])
def test_a_denitrification_balances_whatever_unit_nitrate_is_in(
    tmp_path, units, n_content, per_g_n, nitrate_cod
):
    """1 g COD is oxidized, by 14/40 g N of nitrate reduced to N2: one reaction,
    written with nitrate as N, as NO3 and in moles. Twice the nitrate is a leak
    of COD in each, by the same amount."""
    text = """
model: {{name: denit}}
species:
  - {{name: SS, units: g_COD/m3, composition: {{COD: 1.0}}}}
  - {{name: NO3, units: {units}, composition: {{COD: {cod!r}, N: {n!r}}}, nitrogen_form: oxidized}}
  - {{name: XB, units: g_COD/m3, composition: {{COD: 1.0}}}}
parameters: {{mu: {{value: 1.0, units: 1/d}}}}
reactions:
  - {{name: denit, rate: "mu * [XB]", stoichiometry: {{SS: -2.0, XB: 1.0, NO3: {nu!r}}}}}
"""

    def model(times):
        nu = -times * 14 / 40 * per_g_n
        filled = text.format(units=units, cod=nitrate_cod * n_content, n=n_content, nu=nu)
        return aquakin.load_model_from_file(_write(tmp_path, filled, "denit.yaml"))

    right = model(1)
    assert right.check_conservation() == [] and right.check_nitrogen() == []
    ((_, quantity, leak),) = model(2).check_conservation()
    assert quantity == "COD"
    # The extra 14/40 g N takes up 40/14 g COD per g N in becoming N2.
    assert abs(leak) == pytest.approx(1.0, rel=1e-9)


_TWO_OXIDIZED = """
model: {name: toy_nitrite, version: "1.0"}
species:
  - {name: SNO2, units: gN/m3, default_concentration: 1.0, composition: {N: 1.0}, nitrogen_form: oxidized}
  - {name: SNO3, units: gN/m3, default_concentration: 1.0, composition: {N: 1.0}, nitrogen_form: oxidized}
parameters:
  k: {value: 1.0}
reactions:
  - name: nitrate_to_nitrite
    rate: "k * [SNO3]"
    stoichiometry: {SNO3: -1, SNO2: 1}
  - name: nitrite_to_n2
    rate: "k * [SNO2]"
    stoichiometry: {SNO2: -1}
"""


@pytest.fixture(scope="module")
def two_oxidized(tmp_path_factory):
    """A model with nitrite and nitrate and no nitrogen gas state."""
    return aquakin.load_model_from_file(
        _write(tmp_path_factory.mktemp("nitrite"), _TWO_OXIDIZED, "toy_nitrite.yaml")
    )


def test_several_oxidized_species_without_a_nitrogen_gas_must_name_the_nitrate(two_oxidized):
    """With nitrite and nitrate declared oxidized and no nitrogen gas, which one
    N2 is reduced from is not declared, so the audit asks for it; named, the
    N2 that nitrite reduction releases is credited and its balance closes."""
    from aquakin.utils.balance import conservation_residuals, nitrogen_residuals

    with pytest.raises(ValueError, match="several oxidized nitrogen species"):
        two_oxidized.check_nitrogen()
    _, _, plain = conservation_residuals(two_oxidized, two_oxidized.composition())
    np.testing.assert_array_equal(plain[:, 0], [0.0, -1.0])
    _, credited = nitrogen_residuals(two_oxidized, two_oxidized.composition(), nitrate="SNO2")
    np.testing.assert_array_equal(credited, [0.0, 0.0])
    assert two_oxidized.check_nitrogen(nitrate="SNO2") == []


def test_tracked_nitrogen_gases_are_the_species_declared_gas():
    """Every species declared ``nitrogen_form: gas``, in model order."""
    from aquakin.utils.balance import tracked_nitrogen_gases

    assert tracked_nitrogen_gases(aquakin.load_model("asmn_n2o")) == ["SNO", "SN2O", "SN2"]
    assert tracked_nitrogen_gases(aquakin.load_model("adm1")) == []
