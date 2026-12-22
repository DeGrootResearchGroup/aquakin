"""Direct kernel tests for the effluent / cost metric functions.

These exercise the public metric kernels on hand-built concentration vectors
with closed-form expected values -- no plant solve. They were previously
covered only transitively (``derived_BOD`` / ``derived_TKN`` via
``effluent_averages`` and the EQI; ``operational_cost_index`` via
``evaluate_bsm1``), so a regression in a coefficient could slip through.
"""

import jax.numpy as jnp
import pytest

import aquakin


def test_derived_BOD_matches_closed_form(asm1):
    # BOD5 proxy = 0.25 * (SS + XS + (1 - f_P) * (XB_H + XB_A)), f_P = 0.08.
    C = asm1.concentrations(
        {"SS": 10.0, "XS": 20.0, "XB_H": 100.0, "XB_A": 50.0}, base="zero"
    )
    expected = 0.25 * (10.0 + 20.0 + (1.0 - 0.08) * (100.0 + 50.0))  # = 42.0
    assert float(aquakin.derived_BOD(C, asm1)) == pytest.approx(expected)


def test_derived_TKN_matches_closed_form(asm1):
    # TKN = SNH + SND + XND + i_XB*(XB_H + XB_A) + i_XP*(XP + XI),
    # with i_XB = 0.086, i_XP = 0.06.
    C = asm1.concentrations(
        {"SNH": 5.0, "SND": 2.0, "XND": 3.0, "XB_H": 100.0, "XB_A": 50.0,
         "XP": 30.0, "XI": 40.0},
        base="zero",
    )
    expected = (5.0 + 2.0 + 3.0
                + 0.086 * (100.0 + 50.0)
                + 0.06 * (30.0 + 40.0))            # = 27.1
    assert float(aquakin.derived_TKN(C, asm1)) == pytest.approx(expected)


def test_derived_kernels_vectorize_over_a_trajectory(asm1):
    # The kernels index C[..., i], so a 2-D (n_t, n_species) trajectory maps to a
    # leading-axis vector with no rank branch.
    row = asm1.concentrations(
        {"SS": 10.0, "XS": 20.0, "XB_H": 100.0, "XB_A": 50.0}, base="zero"
    )
    traj = jnp.stack([row, 2.0 * row])             # (2, n_species)
    bod = aquakin.derived_BOD(traj, asm1)
    assert bod.shape == (2,)
    # linear in C, so doubling the state doubles BOD
    assert float(bod[1]) == pytest.approx(2.0 * float(bod[0]))


def test_operational_cost_index_bsm1_form():
    # BSM1 OCI = aeration + pumping + mixing + 5 * sludge_production.
    assert aquakin.operational_cost_index(10.0, 5.0, 2.0) == pytest.approx(25.0)
    # weight is exactly 5 on the sludge term
    base = aquakin.operational_cost_index(10.0, 5.0, 0.0)
    assert aquakin.operational_cost_index(10.0, 5.0, 1.0) - base == pytest.approx(5.0)
    # the optional mixing term adds directly (default 0 keeps the Copp 2002 form)
    assert aquakin.operational_cost_index(10.0, 5.0, 2.0, mixing=3.0) == pytest.approx(28.0)
    assert isinstance(aquakin.operational_cost_index(1.0, 1.0, 1.0), float)


# ----- COD and BOD read from the model (not ASM1's species) -----------------
#
# The COD species and the biodegradable fractions come from each model; the
# expected values here are written out by hand from the models' published
# matrices (Henze et al. 2000), with the inert fractions read by name.

_COD_SPECIES = {
    "asm2d": ("SF", "SA", "SI", "XI", "XS", "XH", "XPAO", "XPHA", "XAUT"),
    "asm3": ("SS", "SI", "XI", "XS", "XH", "XSTO", "XA"),
}


def _distinct(model):
    """A state with a different concentration in every species."""
    return jnp.arange(1.0, model.n_species + 1.0) * 1.7


def _hand_bod(name, C, p):
    """0.25 x the biodegradable COD: substrates and storage whole, hydrolysed
    XS less its soluble-inert share fSI, biomass less its decay-inert share fXI."""
    index = aquakin.load_model(name).species_index
    c = {s: float(C[index[s]]) for s in _COD_SPECIES[name]}
    if name == "asm2d":
        whole = c["SF"] + c["SA"] + c["XPHA"]
        biomass = c["XH"] + c["XPAO"] + c["XAUT"]
    else:
        whole = c["SS"] + c["XSTO"]
        biomass = c["XH"] + c["XA"]
    return 0.25 * (whole + (1.0 - p["fSI"]) * c["XS"] + (1.0 - p["fXI"]) * biomass)


@pytest.mark.parametrize("name", sorted(_COD_SPECIES))
def test_derived_COD_counts_every_cod_species_of_the_model(name):
    """On ASM2d / ASM3 the COD is the sum of that model's COD species, not of the
    ASM1-named ones it happens to share (SI, XI, XS)."""
    model = aquakin.load_model(name)
    C = _distinct(model)
    expected = sum(float(C[model.species_index[s]]) for s in _COD_SPECIES[name])
    assert float(aquakin.derived_COD(C, model)) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("name", sorted(_COD_SPECIES))
def test_derived_BOD_weighs_the_models_biodegradable_cod(name):
    """BOD on ASM2d / ASM3 (which have no SS / XB_H) is 0.25 x the biodegradable
    COD, and it follows the inert fractions of the parameters given."""
    model = aquakin.load_model(name)
    C = _distinct(model)
    defaults = model.default_parameters()
    p = {k: float(defaults[model.param_index[k]]) for k in ("fSI", "fXI")}
    assert float(aquakin.derived_BOD(C, model)) == pytest.approx(
        _hand_bod(name, C, p), rel=1e-12
    )
    p2 = {"fSI": 0.05, "fXI": 0.15}
    params = defaults
    for k, v in p2.items():
        params = params.at[model.param_index[k]].set(v)
    assert float(aquakin.derived_BOD(C, model, params=params)) == pytest.approx(
        _hand_bod(name, C, p2), rel=1e-12
    )


def test_derived_BOD_f_P_needs_an_f_P_parameter():
    """``f_P`` overrides ASM1's parameter; on a model without one it raises and
    says to pass the parameters instead, which works."""
    asm3 = aquakin.load_model("asm3")
    C = _distinct(asm3)
    with pytest.raises(ValueError, match=r"has no f_P parameter.*pass params="):
        aquakin.derived_BOD(C, asm3, f_P=0.08)
    params = asm3.default_parameters().at[asm3.param_index["fXI"]].set(0.08)
    p = {"fSI": float(params[asm3.param_index["fSI"]]), "fXI": 0.08}
    assert float(aquakin.derived_BOD(C, asm3, params=params)) == pytest.approx(
        _hand_bod("asm3", C, p), rel=1e-12
    )


def test_derived_BOD_f_P_overrides_the_asm1_parameter(asm1):
    C = asm1.concentrations({"SS": 10.0, "XS": 20.0, "XB_H": 100.0, "XB_A": 50.0}, base="zero")
    expected = 0.25 * (10.0 + 20.0 + (1.0 - 0.2) * 150.0)
    assert float(aquakin.derived_BOD(C, asm1, f_P=0.2)) == pytest.approx(expected, rel=1e-12)


# XB decays by two routes leaving different inert shares, so its biodegradable
# COD is not one number. No composition: the COD species come from the units.
_TWO_ROUTES = """
model: {name: bod_two_routes, version: "1.0", description: "test", references: []}
species:
  - {name: S,  units: "g_COD/m3", default_concentration: 1.0}
  - {name: XB, units: "g_COD/m3", default_concentration: 1.0}
  - {name: XI, units: "g_COD/m3", default_concentration: 1.0}
  - {name: SN, units: "g_N/m3",   default_concentration: 1.0}
conditions: [{name: T, units: K, default: 293.15}]
reactions:
  - name: growth
    rate: "k * [S]"
    parameters: {k: {value: 1.0}}
    stoichiometry: {S: -1, XB: 1}
  - name: decay_a
    rate: "k * [XB]"
    parameters: {k: {value: 1.0}}
    stoichiometry: {XB: -1, XI: 0.1, S: 0.9}
  - name: decay_b
    rate: "k * [XB]"
    parameters: {k: {value: 1.0}}
    stoichiometry: {XB: -1, XI: 0.2, S: 0.8}
"""


def _model_file(tmp_path, text):
    path = tmp_path / "m.yaml"
    path.write_text(text)
    return aquakin.load_model_from_file(path)


def test_undetermined_bod_raises_and_cod_still_works(tmp_path):
    """A species whose consuming reactions leave different inert shares has no
    single biodegradable fraction: BOD raises and names COD, whose value (from
    the units: S + XB + XI, SN being nitrogen) is then exact."""
    model = _model_file(tmp_path, _TWO_ROUTES)
    C = jnp.asarray([1.0, 2.0, 4.0, 8.0])
    with pytest.raises(ValueError, match=r"BOD cannot be determined; use substrate=\"COD\""):
        aquakin.derived_BOD(C, model)
    assert float(aquakin.derived_COD(C, model)) == pytest.approx(7.0, rel=1e-12)


def test_cod_needs_readable_units_or_a_composition(tmp_path):
    model = _model_file(tmp_path, _TWO_ROUTES.replace('"g_N/m3"', '"furlongs"'))
    with pytest.raises(ValueError, match=r"units of \['SN'\] do not say whether they carry COD"):
        aquakin.derived_COD(jnp.ones(4), model)


def test_cod_needs_a_cod_species(tmp_path):
    model = _model_file(tmp_path, _TWO_ROUTES.replace('"g_COD/m3"', '"g_N/m3"'))
    with pytest.raises(ValueError, match="has no species that carries COD"):
        aquakin.derived_COD(jnp.ones(4), model)


@pytest.mark.parametrize(
    "metric, expected",
    [
        (aquakin.derived_TSS, 0.75 * 10.0),  # 0.75 x XS
        (aquakin.derived_COD, 10.0),  # XS carries 1 g COD / g COD
        (aquakin.derived_TKN, 4.0),  # SNH, with no organic N present
        (aquakin.derived_BOD, None),
    ],
)
def test_a_concentration_array_without_a_model_names_it(metric, expected, asm1):
    """Given a bare concentration array, a derived quantity says it needs the
    model rather than failing on ``None`` inside; passing the model, as the
    message says, gives the quantity."""
    C = asm1.concentrations({"XS": 10.0, "SNH": 4.0}, base="zero")
    with pytest.raises(TypeError, match=r"also need model; pass model="):
        metric(C)
    value = float(metric(C, asm1))
    if expected is not None:
        assert value == pytest.approx(expected, rel=1e-12)
    else:
        assert value > 0.0


@pytest.mark.parametrize("metric", [aquakin.effluent_averages, aquakin.effluent_quality_index])
def test_the_explicit_form_names_what_is_missing_and_works_once_given(metric, asm1):
    """Given a time vector, the effluent metrics name the missing arguments
    rather than failing inside the integral; passing them, as the message
    says, gives the value of a constant effluent."""
    t = jnp.array([0.0, 2.0])
    C = jnp.stack([asm1.concentrations({"SNH": 4.0, "SNO": 6.0}, base="zero")] * 2)
    with pytest.raises(TypeError, match=r"need C_traj, Q_traj and model; missing Q_traj, model\."):
        metric(t, C)
    Q = jnp.array([500.0, 500.0])
    value = metric(t, C, Q, asm1)
    if metric is aquakin.effluent_averages:
        assert float(value["SNH"]) == pytest.approx(4.0, rel=1e-12)
        assert float(value["SNO"]) == pytest.approx(6.0, rel=1e-12)
    else:
        # EQI of a constant effluent: Q * (B_TKN*TKN + B_NO*SNO) / 1000, with TKN = SNH here.
        assert float(value) == pytest.approx(500.0 * (30.0 * 4.0 + 10.0 * 6.0) / 1000.0, rel=1e-12)


def _mixed_unit_lumped_tss_model(tss_units: str = "g/m3", tss_stoich_scale: float = 1.0):
    """Build a minimal mixed-unit model with particulates in kg/m3 and XTSS in ``tss_units``."""
    from aquakin.core.compiler import compile_model
    from aquakin.schema.loader import parse_model_yaml
    from aquakin.schema.model_spec import ModelSpec

    w = -750.0 * tss_stoich_scale
    doc = parse_model_yaml(
        f"""
model: {{name: mixed_unit_lumped_tss, version: "1.0", description: "mixed-unit XTSS", references: []}}
species:
  - {{name: SNO, description: "Nitrate", default_concentration: 0.0, units: "g/m3"}}
  - {{name: SND, description: "Soluble organic N", default_concentration: 0.0, units: "g/m3"}}
  - {{name: SNH, description: "Ammonia", default_concentration: 0.0, units: "g/m3"}}
  - {{name: XND, description: "Particulate organic N", default_concentration: 0.0, units: "kg_N/m3"}}
  - {{name: SS, description: "Readily biodegradable", default_concentration: 0.0, units: "g/m3"}}
  - {{name: SI, description: "Soluble inert", default_concentration: 0.0, units: "g/m3"}}
  - {{name: XI, description: "Particulate inert", default_concentration: 0.0, units: "kg_COD/m3"}}
  - {{name: XS, description: "Slowly biodegradable", default_concentration: 0.0, units: "kg_COD/m3"}}
  - {{name: XB_H, description: "Heterotrophs", default_concentration: 0.1, units: "kg COD/m3"}}
  - {{name: XB_A, description: "Autotrophs", default_concentration: 0.0, units: "kg_COD/m3"}}
  - {{name: XP, description: "Products", default_concentration: 0.0, units: "kg_COD/m3"}}
  - {{name: XTSS, description: "Total suspended solids", default_concentration: {75.0 * tss_stoich_scale}, units: "{tss_units}", lumped_tss: true}}
parameters:
  i_XB: {{value: 0.086, units: "g/g"}}
  i_XP: {{value: 0.06, units: "g/g"}}
  k: {{value: 0.0, units: "1/d"}}
reactions:
  - {{name: r_xnd, rate: "k * [XND]", stoichiometry: {{XND: -1.0, XTSS: 0.0}}}}
  - {{name: r_xi, rate: "k * [XI]", stoichiometry: {{XI: -1.0, XTSS: {w}}}}}
  - {{name: r_xs, rate: "k * [XS]", stoichiometry: {{XS: -1.0, XTSS: {w}}}}}
  - {{name: r_xbh, rate: "k * [XB_H]", stoichiometry: {{XB_H: -1.0, XTSS: {w}}}}}
  - {{name: r_xba, rate: "k * [XB_A]", stoichiometry: {{XB_A: -1.0, XTSS: {w}}}}}
  - {{name: r_xp, rate: "k * [XP]", stoichiometry: {{XP: -1.0, XTSS: {w}}}}}
"""
    )
    return compile_model(ModelSpec.model_validate(doc))


@pytest.mark.parametrize(("tss_units", "tss_scale"), [("g_TSS/m3", 1.0), ("kg_TSS/m3", 1e-3)])
def test_effluent_quality_index_scales_lumped_tss_once_for_mixed_units(tss_units, tss_scale):
    """For a mixed-unit model whose particulates are in kg/m3 and XTSS is in
    g/m3 or kg/m3, lumped_tss_weights encodes XTSS-unit / particulate-unit.
    Evaluating EQI must apply those weights to raw model-unit concentrations
    and scale the resulting TSS state to g/m3 once."""
    import numpy as np

    from aquakin.plant._constants import lumped_tss_state, model_tss_grams

    model = _mixed_unit_lumped_tss_model(tss_units=tss_units, tss_stoich_scale=tss_scale)
    assert lumped_tss_state(model) == "XTSS"

    t = jnp.array([0.0, 1.0])
    C = np.zeros((2, model.n_species))
    C[:, model.species_index["XB_H"]] = 0.1  # 0.1 kg COD/m3 = 100 g COD/m3
    C[:, model.species_index["XTSS"]] = 75.0 * tss_scale  # 75 g TSS/m3
    Q = jnp.array([1.0, 1.0])

    assert np.allclose(np.asarray(model_tss_grams(jnp.asarray(C), model)), 75.0, rtol=1e-12)
    # Hand-computed EQI (Q = 1 m3/d, weights TSS=2, COD=1, BOD=2, TKN=30, SNO=10):
    #   TSS = 0.1 * 750 = 75 g/m3; COD = 100 g/m3; BOD = 25 g/m3 (0.25 * COD);
    #   TKN = 0.086 * 100 = 8.6 g/m3; SNO = 0.
    expected = (2.0 * 75.0 + 1.0 * 100.0 + 2.0 * 25.0 + 30.0 * 8.6 + 10.0 * 0.0) * 1e-3
    assert float(aquakin.effluent_quality_index(t, jnp.asarray(C), Q, model)) == pytest.approx(
        expected, rel=1e-12
    )


def test_model_tss_grams_converts_non_lumped_mixed_units(asm1_kg):
    """For a model without a TSS state, model_tss_grams converts species to
    g/m3 before applying the COD-to-TSS factor."""
    from aquakin.plant._constants import model_tss_grams

    C = jnp.zeros((1, asm1_kg.n_species)).at[0, asm1_kg.species_index["XB_H"]].set(0.1)
    assert float(model_tss_grams(C, asm1_kg)[0]) == pytest.approx(75.0, rel=1e-12)
