"""Direct kernel tests for the effluent / cost metric functions.

These exercise the public metric kernels on hand-built concentration vectors
with closed-form expected values -- no plant solve. They were previously
covered only transitively (``derived_BOD`` / ``derived_TKN`` via
``effluent_averages`` and the EQI; ``operational_cost_index`` via
``evaluate_bsm1``), so a regression in a coefficient could slip through.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant.metrics import (
    aeration_energy,
    heating_energy,
    mixing_energy,
    operational_cost_index_bsm2,
    pumping_energy_bsm2,
    time_average,
)
from aquakin.plant.streams import StreamSeries
from tests.helpers import model_parameters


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


# ----- a varying record on an uneven grid -----------------------------------
#
# Every expected value below is worked with numpy from formulas written out
# here, on a record whose flow, concentrations and time steps all change, so
# that a lost weight, a lost time step or half a trapezoid shows.

_T = np.array([0.0, 0.5, 2.0, 3.0, 7.0])
_Q = np.array([18000.0, 30000.0, 12000.0, 21000.0, 9000.0])
_STATE = {
    "SI": 28.0, "SS": 5.0, "XI": 11.0, "XS": 8.0, "XB_H": 13.0, "XB_A": 3.0, "XP": 7.0,
    "SNO": 9.0, "SNH": 2.0, "SND": 1.0, "XND": 1.5,
}
_SHAPE = np.array([1.0, 2.5, 0.4, 1.7, 3.0])
_COMPOSITION = {"i_XB": 0.08, "i_XP": 0.05, "f_P": 0.1}


def _varying(model):
    """``C(t)``, ``(5, n_species)``: each species its own multiple of time."""
    C = np.zeros((_T.size, model.n_species))
    for k, (name, value) in enumerate(_STATE.items()):
        C[:, model.species_index[name]] = value * _SHAPE ** (0.5 + 0.1 * k)
    return C


def _by_hand(model, C, i_XB=0.086, i_XP=0.06, f_P=0.08):
    """The published BSM quantities (Alex et al. 2008), at each time."""
    c = {s: C[:, model.species_index[s]] for s in _STATE}
    solids = c["XI"] + c["XS"] + c["XB_H"] + c["XB_A"] + c["XP"]
    biomass = c["XB_H"] + c["XB_A"]
    return {
        "TSS": 0.75 * solids,
        "COD": c["SI"] + c["SS"] + solids,
        "BOD": 0.25 * (c["SS"] + c["XS"] + (1.0 - f_P) * biomass),
        "TKN": c["SNH"] + c["SND"] + c["XND"] + i_XB * biomass + i_XP * (c["XP"] + c["XI"]),
        "SNH": c["SNH"],
        "SNO": c["SNO"],
    }


@pytest.mark.parametrize("composition", [{}, _COMPOSITION], ids=["default", "given"])
def test_the_effluent_averages_weigh_each_interval_by_its_flow_and_its_length(asm1, composition):
    """``sum(C_mid Q_mid dt) / sum(Q_mid dt)`` with the interval means, on the
    composition of the parameters given."""
    C = _varying(asm1)
    got = aquakin.effluent_averages(_T, C, _Q, asm1, params=model_parameters(asm1, composition))
    weight = 0.5 * (_Q[1:] + _Q[:-1]) * np.diff(_T)
    for name, v in _by_hand(asm1, C, **composition).items():
        expected = np.sum(0.5 * (v[1:] + v[:-1]) * weight) / np.sum(weight)
        assert got[name] == pytest.approx(expected, rel=1e-9), name


@pytest.mark.parametrize("composition", [{}, _COMPOSITION], ids=["default", "given"])
def test_the_eqi_of_a_varying_effluent_is_its_mean_weighted_load(asm1, composition):
    """``1/T int Q (2 TSS + COD + 2 BOD + 30 TKN + 10 SNO) dt / 1000`` by the
    trapezoid, on the composition of the parameters given."""
    C = _varying(asm1)
    q = _by_hand(asm1, C, **composition)
    load = _Q * (2 * q["TSS"] + q["COD"] + 2 * q["BOD"] + 30 * q["TKN"] + 10 * q["SNO"]) * 1e-3
    got = aquakin.effluent_quality_index(_T, C, _Q, asm1, params=model_parameters(asm1, composition))
    assert got == pytest.approx(np.trapezoid(load, _T) / 7.0, rel=1e-12)


def test_two_samples_make_a_window_and_two_at_one_time_do_not(asm1):
    """Over ``[0, 1]`` with the flow going 1 to 3 and ammonia 2 to 6, the
    average is the interval's, 4; at one time (either side of a step) it is the
    value that holds from there, 6."""
    C = jnp.stack([asm1.concentrations({"SNH": s}, base="zero") for s in (2.0, 6.0)])
    Q = jnp.asarray([1000.0, 3000.0])
    average = lambda t: aquakin.effluent_averages(jnp.asarray(t), C, Q, asm1)["SNH"]
    assert average([0.0, 1.0]) == pytest.approx(4.0, rel=1e-9)
    assert average([1.0, 1.0]) == pytest.approx(6.0, rel=1e-12)


def test_a_step_at_the_start_of_the_window_does_not_empty_it(asm1):
    """Samples of 2, 4 and 8 at times 0, 0 and 1: the step at 0 takes no time,
    so the average is (4 + 8) / 2 = 6; all three at one time leave the last."""
    C = jnp.stack([asm1.concentrations({"SNH": s}, base="zero") for s in (2.0, 4.0, 8.0)])
    average = lambda t: aquakin.effluent_averages(jnp.asarray(t), C, jnp.full(3, 1000.0), asm1)["SNH"]
    assert average([0.0, 0.0, 1.0]) == pytest.approx(6.0, rel=1e-9)
    assert average([1.0, 1.0, 1.0]) == pytest.approx(8.0, rel=1e-12)


def test_a_stream_is_read_with_its_own_model_unless_another_is_given(asm1, asm1_kg):
    """The second argument of the effluent metrics, and ``model`` of the derived
    quantities, overrides the stream's own model: here one that reads the same
    COD numbers as kilograms."""
    C = jnp.asarray(_varying(asm1))
    stream = StreamSeries(t=jnp.asarray(_T), Q=jnp.asarray(_Q), C=C, model=asm1)
    own = aquakin.effluent_quality_index(_T, C, _Q, asm1)
    other = aquakin.effluent_quality_index(_T, C, _Q, asm1_kg)
    assert aquakin.effluent_quality_index(stream) == pytest.approx(own, rel=1e-12)
    assert aquakin.effluent_quality_index(stream, asm1_kg) == pytest.approx(other, rel=1e-12)
    assert other > 100.0 * own
    tkn = aquakin.derived_TKN(stream, asm1_kg)
    assert float(tkn[0]) == pytest.approx(float(aquakin.derived_TKN(C, asm1_kg)[0]), rel=1e-12)
    assert float(tkn[0]) > 100.0 * float(aquakin.derived_TKN(stream)[0])


def test_the_time_average_is_the_trapezoid_and_the_last_value_of_no_window():
    """Along either axis; of no width, the last sample, with a finite
    derivative (1 on that sample, 0 on the others)."""
    v = np.stack([_Q, _Q**2])
    expected = np.trapezoid(v, _T, axis=1) / 7.0
    np.testing.assert_allclose(time_average(v.T, _T), expected, rtol=1e-12)
    np.testing.assert_allclose(time_average(v, _T, axis=1), expected, rtol=1e-12)
    assert float(time_average(np.array([1.0, 5.0]), np.array([0.0, 2.0]))) == pytest.approx(3.0, rel=1e-12)
    at_once = jnp.asarray([3.0, 3.0])
    assert float(time_average(jnp.asarray([1.0, 5.0]), at_once)) == 5.0
    np.testing.assert_array_equal(
        jax.grad(lambda x: time_average(x, at_once))(jnp.asarray([1.0, 5.0])), [0.0, 1.0]
    )


def test_tkn_takes_either_nitrogen_content_alone(asm1):
    """One content given leaves the other at the model's own."""
    C = asm1.concentrations({"XB_H": 100.0, "XI": 50.0}, base="zero")
    assert float(aquakin.derived_TKN(C, asm1, i_XB=0.1)) == pytest.approx(10.0 + 0.06 * 50.0, rel=1e-12)
    assert float(aquakin.derived_TKN(C, asm1, i_XP=0.1)) == pytest.approx(8.6 + 5.0, rel=1e-12)


def test_tkn_is_in_the_unit_the_model_gives_its_ammonia(asm1):
    """A model in kg/m3 throughout: 5 g N/m3 of ammonia and 0.086 x 100 of
    biomass nitrogen are 0.0136 kg N/m3."""
    kilograms = {s: u.replace("g", "kg", 1) for s, u in asm1.species_units.items() if s != "SALK"}
    model = dataclasses.replace(
        asm1, name="asm1_all_kg", species_units={**asm1.species_units, **kilograms}
    )
    C = model.concentrations({"SNH": 5e-3, "XB_H": 0.1}, base="zero")
    assert float(aquakin.derived_TKN(C, model)) == pytest.approx(0.0136, rel=1e-12)


def test_a_model_without_the_asm1_contents_takes_the_shipped_asm1s(asm1):
    """``i_XB = 0.086``, ``i_XP = 0.06`` and ``f_P = 0.08``, the shipped ASM1's
    own, stand in for contents a model does not declare."""
    from types import SimpleNamespace

    from aquakin.plant.metrics import _composition

    assert _composition(SimpleNamespace(param_index={})) == (0.086, 0.06, 0.08)
    assert _composition(None) == (0.086, 0.06, 0.08)
    assert _composition(asm1) == (0.086, 0.06, 0.08)


# Biomass decays two at a time, leaving 0.4 of inert: 0.4 / 2 = 20 % is not
# biodegradable, which only the ratio of the two coefficients gives.
_DECAY_BY_TWO = """
model: {name: decay_by_two, version: "1.0", description: "test", references: []}
species:
  - {name: S,  units: "g_COD/m3", default_concentration: 1.0}
  - {name: XB, units: "g_COD/m3", default_concentration: 1.0}
  - {name: XI, units: "g_COD/m3", default_concentration: 1.0}
conditions: [{name: T, units: K, default: 293.15}]
reactions:
  - name: growth
    rate: "k * [S]"
    parameters: {k: {value: 1.0}}
    stoichiometry: {S: -1, XB: 1}
  - name: decay
    rate: "k * [XB]"
    parameters: {k: {value: 1.0}}
    stoichiometry: {XB: -2, XI: 0.4, S: 1.6}
"""


def test_the_inert_share_is_per_unit_of_biomass_consumed(tmp_path):
    model = _model_file(tmp_path, _DECAY_BY_TWO)
    C = jnp.asarray([10.0, 100.0, 50.0])
    assert float(aquakin.derived_BOD(C, model)) == pytest.approx(0.25 * (10.0 + 0.8 * 100.0), rel=1e-12)


def test_cod_and_bod_weigh_a_species_by_its_cod_content(wats_sewer):
    """Sulfide takes 2 g O2 per g S to oxidize (H2S + 2 O2 -> H2SO4 is 64 / 32)."""
    C = wats_sewer.concentrations({"sumS": 3.0}, base="zero")
    assert float(aquakin.derived_COD(C, wats_sewer)) == pytest.approx(6.0, rel=1e-12)
    assert float(aquakin.derived_BOD(C, wats_sewer)) == pytest.approx(1.5, rel=1e-12)


# ----- benchmark constants and defaults -------------------------------------


def test_raw_sewage_has_65_percent_of_its_biodegradable_cod_as_bod5(asm1):
    """The BSM2 weight of bypassed sewage, where a treated effluent's is 0.25."""
    from aquakin.plant.metrics import BOD5_RAW_FACTOR

    C = asm1.concentrations({"SS": 100.0}, base="zero")
    assert float(aquakin.derived_BOD(C, asm1, factor=BOD5_RAW_FACTOR)) == pytest.approx(65.0, rel=1e-12)


@pytest.mark.parametrize(
    ("stream", "kwh_per_m3"),
    [
        ("internal", 0.004), ("ras", 0.008), ("wastage", 0.05),
        ("primary_underflow", 0.075), ("thickener_underflow", 0.060), ("dewatering_underflow", 0.004),
    ],
)
def test_each_bsm2_pump_has_its_own_factor(stream, kwh_per_m3):
    """The recycle, RAS and wastage factors are those of the updated BSM1
    evaluation (Alex et al. 2008). The other three are BSM2's, as the
    open-source bsm2-python defines them (PF_QPU, PF_QTU and PF_QDO in its
    plantperformanceinit_bsm2.py)."""
    assert pumping_energy_bsm2(_T, {stream: _Q}) == pytest.approx(
        kwh_per_m3 * np.trapezoid(_Q, _T) / 7.0, rel=1e-12
    )


def test_the_benchmark_defaults_of_the_energy_kernels():
    """Saturation 8 g O2/m3, digester at 35 C, and mixing below a kLa of 20 /d,
    a tank at exactly 20 counting as aerated."""
    t = np.array([0.0, 1.0])
    kla = np.array([[90.0], [90.0]])
    assert aeration_energy(t, kla, np.array([1000.0])) == pytest.approx(8.0 * 90.0 * 1000.0 / 1800.0, rel=1e-12)
    assert heating_energy(t, np.array([100.0, 100.0]), 15.0) == pytest.approx(
        24.0 * 20.0 * 100.0 * 1000.0 * 4.186 / 86400.0, rel=1e-12
    )
    for value, mixed in ((19.9, 1000.0), (20.0, 0.0), (21.0, 0.0)):
        me = mixing_energy(t, np.full((2, 1), value), np.array([1000.0]), 0.0)
        assert me == pytest.approx(24.0 * 0.005 * mixed, rel=1e-12, abs=0), value


def test_mixing_counts_the_unaerated_time_and_the_volume_held_then():
    """Two tanks over 7 d. A fixed 1000 m3 is unaerated at the first two of the
    five samples: (0.5 + 0.75) / 7 of the time by the trapezoid. A tank whose
    volume varies counts the volume it held while unaerated, not its mean."""
    kla = np.array([[0.0, 0.0], [0.0, 100.0], [100.0, 0.0], [100.0, 0.0], [100.0, 0.0]])
    volume = np.array([500.0, 900.0, 700.0, 600.0, 800.0])
    off = (kla < 20.0).astype(float)
    fixed = mixing_energy(_T, kla, np.array([1000.0, 2000.0]), 3400.0)
    share = np.trapezoid(off, _T, axis=0) / 7.0
    assert share[0] == pytest.approx(1.25 / 7.0, rel=1e-12)
    assert fixed == pytest.approx(0.12 * (1000.0 * share[0] + 2000.0 * share[1] + 3400.0), rel=1e-12)
    volumes = np.stack([np.full(5, 1000.0), volume], axis=1)
    varying = mixing_energy(_T, kla, volumes, 3400.0)
    held = np.trapezoid(off[:, 1] * volume, _T) / 7.0
    assert varying == pytest.approx(0.12 * (1000.0 * share[0] + held + 3400.0), rel=1e-12)


def test_the_bsm2_cost_index_weighs_each_term():
    """``AE + PE + ME + 3 sludge + 3 carbon - 6 CH4 + max(0, HE - 7 CH4)``,
    with more heating than the methane covers."""
    index = operational_cost_index_bsm2(
        aeration=10.0, pumping=5.0, mixing=3.0, sludge_production=2.0, carbon=4.0, methane=11.0, heating=100.0
    )
    assert index == pytest.approx(18.0 + 6.0 + 12.0 - 66.0 + (100.0 - 77.0), rel=1e-12)
