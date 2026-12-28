"""``precipitation.ion_pairs``: the unpaired share of each paired ion.

The references are independent of the engine's route (which speciates with
conditional constants and solves the balances in log space by Newton):

- one pair (``CaCO3``) without activity coefficients has a closed form, the
  root of a quadratic, at 25 °C and, through its enthalpy, at 35 °C;
- every pair together with Davies activities is checked against a second
  solver written here in activities (each ligand's forms summed per unit of
  its free activity, as the pairs' sources tabulate them), solved by SciPy,
  both at a given ionic strength and with the ionic strength solved with the
  pairs;
- the gradient by the implicit function theorem against central differences.
"""

import textwrap
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import fsolve

import aquakin
from aquakin.core.ion_pairs import ION_PAIRS
from aquakin.core.ph_solver import debye_huckel_A, equilibrium_constants
from aquakin.core.temperature import van_t_hoff_factor
from aquakin.schema.model_spec import SpeciationUnitsWarning

ALL_PAIRS = list(ION_PAIRS)
TOTALS = {"S_Ca": 2.7, "S_Mg": 5.2, "S_IC": 72.0, "S_PO4": 3.1, "S_NH": 70.0}  # mol/m3

_COMPONENTS = """
      Ca: {species: S_Ca, molar_mass: 1000}
      Mg: {species: S_Mg, molar_mass: 1000}
      carbonate: {species: S_IC, molar_mass: 1000}
      phosphate: {species: S_PO4, molar_mass: 1000}"""


def _model_yaml(name, *, activity_model="davies", pairs=ALL_PAIRS, components=_COMPONENTS,
                ionic_strength="ionic_strength_offset: 0.1", extra=""):
    block = ""
    if pairs is not None:
        block = (
            "ion_pairs:\n  components:"
            + textwrap.indent(textwrap.dedent(components), "    ")
            + f"\n  pairs: [{', '.join(pairs)}]"
        )
    return textwrap.dedent(
        f"""
        model: {{name: {name}, version: "1.0", description: x}}
        species:
          - {{name: S_Ca, units: mol/m3, default_concentration: 2.7, phase: soluble}}
          - {{name: S_Mg, units: mol/m3, default_concentration: 5.2, phase: soluble}}
          - {{name: S_IC, units: mol/m3, default_concentration: 72.0, phase: soluble}}
          - {{name: S_PO4, units: mol/m3, default_concentration: 3.1, phase: soluble}}
          - {{name: S_NH, units: mol/m3, default_concentration: 70.0, phase: soluble}}
          - {{name: X_calcite, units: mol/m3, default_concentration: 1.0e-3, phase: particulate}}
          - {{name: X_struvite, units: mol/m3, default_concentration: 1.0e-3, phase: particulate}}
        conditions:
          - {{name: T, units: K, default: 298.15}}
          - {{name: pH, default: 7.8}}
          - {{name: I_aq, units: mol/L, default: 0.1}}
        clip_negative_states: true
        precipitation:
          temperature_field: T
          temperature_units: kelvin
          activity_model: {activity_model}
          {ionic_strength}
{textwrap.indent(block, " " * 10)}
          activities:
            - {{name: a_Ca, species: S_Ca, molar_mass: 1000, charge: 2}}
            - {{name: a_Mg, species: S_Mg, molar_mass: 1000, charge: 2}}
            - {{name: a_CO3, species: S_IC, molar_mass: 1000, charge: 2, fraction: carbonate}}
            - {{name: a_HCO3, species: S_IC, molar_mass: 1000, charge: 1, fraction: bicarbonate}}
            - {{name: a_PO4, species: S_PO4, molar_mass: 1000, charge: 3, fraction: phosphate}}
          minerals:
            - name: calcite
              pKsp: 8.48
              solid: X_calcite
              rate_constant: {{value: 1.0, units: "1/d"}}
              ions:
                - {{species: S_Ca, molar_mass: 1000, count: 1, charge: 2}}
                - {{species: S_IC, molar_mass: 1000, count: 1, charge: 2, fraction: carbonate}}
            - name: struvite
              pKsp: 13.26
              solid: X_struvite
              rate_constant: {{value: 1.0, units: "1/d"}}
              ions:
                - {{species: S_Mg, molar_mass: 1000, count: 1, charge: 2}}
                - {{species: S_NH, molar_mass: 1000, count: 1, charge: 1, fraction: ammonia}}
                - {{species: S_PO4, molar_mass: 1000, count: 1, charge: 3, fraction: phosphate}}
        {extra}
        """
    )


def _load(tmp_path_factory, body):
    path = tmp_path_factory.mktemp("pairs") / "m.yaml"
    path.write_text(body)
    return aquakin.load_model_from_file(path)


@pytest.fixture(scope="module")
def paired(tmp_path_factory):
    """Every pair, Davies, the ionic strength solved with the pairs."""
    return _load(tmp_path_factory, _model_yaml("paired"))


@pytest.fixture(scope="module")
def unpaired(tmp_path_factory):
    """The same block without ion_pairs."""
    return _load(tmp_path_factory, _model_yaml("unpaired", pairs=None))


@pytest.fixture(scope="module")
def paired_at_field(tmp_path_factory):
    """Every pair, Davies, the ionic strength read from the I_aq condition."""
    return _load(tmp_path_factory, _model_yaml("at_field", ionic_strength="ionic_strength_field: I_aq"))


@pytest.fixture(scope="module")
def one_pair(tmp_path_factory):
    """CaCO3 alone, no activity coefficients: a closed form."""
    components = """
      Ca: {species: S_Ca, molar_mass: 1000}
      carbonate: {species: S_IC, molar_mass: 1000}"""
    return _load(
        tmp_path_factory,
        _model_yaml("one_pair", activity_model="none", pairs=["CaCO3"], components=components),
    )


_COMPILED: dict = {}


@pytest.fixture(scope="module", autouse=True)
def _release_evaluators():
    """Drop this module's compiled evaluators with it."""
    yield
    _COMPILED.clear()


def _evaluator(model):
    """``f(C, T, pH, I_aq) -> fields``, compiled once per model (the pairing's
    Newton loop is costly to trace on every eager call)."""
    if id(model) not in _COMPILED:
        params = model.default_parameters()

        def f(C, T, pH, I_aq):
            conditions = {"T": jnp.reshape(T, (1,)), "pH": jnp.reshape(pH, (1,)), "I_aq": jnp.reshape(I_aq, (1,))}
            return model.derived_condition_fn(C, params, conditions, 0)

        _COMPILED[id(model)] = (model, jax.jit(f))
    return _COMPILED[id(model)][1]


def _fields(model, *, pH=7.8, T=298.15, I_aq=0.1, C=None):
    C = jnp.asarray(model.default_concentrations() if C is None else C)
    out = _evaluator(model)(C, T, pH, I_aq)
    return {k: float(jnp.ravel(v)[0]) for k, v in out.items()}


# --- the constants, against their sources --------------------------------------

# Pair: (log10 of the formation constant at 25 C, enthalpy in kJ/mol, charge).
# The calcium pairs are Hauduc et al. (2015), Table D.2 (pK = -log K, and
# K(T) = K25 exp(-D/R (1/T - 1/298.15)), from the NIST 2001 database); the
# magnesium pairs are Ohlinger et al. (1998), Table 1, without an enthalpy.
# Transcribed from the papers.
_PUBLISHED = {
    "CaCO3": (3.2, 16.0, 0),
    "CaHCO3": (1.27, -9.2, 1),
    "CaOH": (1.3, 8.3, 1),
    "CaHPO4": (2.66, -18.0, 0),
    "CaH2PO4": (1.35, -24.0, 1),
    "CaPO4": (6.46, 12.9704, -1),
    "MgPO4": (4.80, 0.0, -1),
    "MgHPO4": (2.91, 0.0, 0),
    "MgH2PO4": (0.45, 0.0, 1),
    "MgOH": (2.56, 0.0, 1),
}


def test_each_pair_has_its_published_constant_enthalpy_and_charge():
    """The second solver below reads the same table as the engine, so only this
    comparison sees a wrong constant or an enthalpy of the wrong sign."""
    table = {name: (p.log_K, p.dH / 1000.0, p.charge) for name, p in ION_PAIRS.items()}
    assert set(table) == set(_PUBLISHED)
    for name, published in _PUBLISHED.items():
        assert table[name] == pytest.approx(published, rel=1e-12, abs=0), name


# --- one pair: the closed form ------------------------------------------------


@pytest.mark.parametrize("T", [298.15, 308.15])
def test_one_pair_is_the_root_of_its_quadratic(one_pair, T):
    """CaCO3 alone and ideal: K u_Ca u_C alpha = p, T_Ca = u_Ca + p, T_C = u_C + p,
    with K van't Hoff-corrected by the pair's enthalpy (16 kJ/mol)."""
    pH = 7.8
    K = {k: float(v) for k, v in equilibrium_constants(T).items()}
    h = 10.0**-pH
    alpha = K["co3_1"] * K["co3_2"] / (h * h + K["co3_1"] * h + K["co3_1"] * K["co3_2"])
    k = 10.0**3.2 * np.exp(16.0e3 * float(van_t_hoff_factor(T))) * alpha
    Ca, Ct = 2.7e-3, 72.0e-3
    # k (Ca - p)(Ct - p) = p, the smaller root
    b = -(Ca + Ct + 1.0 / k)
    p = (-b - np.sqrt(b * b - 4.0 * Ca * Ct)) / 2.0
    f = _fields(one_pair, pH=pH, T=T)
    assert f["a_Ca"] == pytest.approx(Ca - p, rel=1e-10)
    assert f["a_CO3"] == pytest.approx((Ct - p) * alpha, rel=1e-10)
    assert f["SI_calcite"] == pytest.approx(np.log10((Ca - p) * (Ct - p) * alpha / 10**-8.48), rel=1e-10)
    # an ion the block does not pair is read in full
    assert f["a_Mg"] == pytest.approx(5.2e-3, rel=1e-15)


# --- every pair: a second solver ----------------------------------------------


def _reference(T, pH, I_fixed=None, I_offset=0.1):
    """Every pair with Davies activities, solved in activities by SciPy.

    Unknowns: the free Ca2+ and Mg2+ concentrations, the CO3 2- and PO4 3-
    activities, and (when ``I_fixed`` is None) the ionic strength: the
    background plus the free mineral ions (Ca2+, Mg2+, CO3 2-, PO4 3-, NH4+)
    and the charged pairs, the convention the engine documents.
    """
    K = {k: float(v) for k, v in equilibrium_constants(T).items()}
    A = float(debye_huckel_A(T))
    aH = 10.0**-pH
    aOH = K["w"] / aH
    tot = {k: v / 1000.0 for k, v in TOTALS.items()}
    vh = float(van_t_hoff_factor(T))
    logK = {n: ION_PAIRS[n].log_K for n in ION_PAIRS}
    Kp = {n: 10.0 ** logK[n] * np.exp(ION_PAIRS[n].dH * vh) for n in ION_PAIRS}

    def g(z, I):
        s = np.sqrt(I)
        return 10.0 ** (-A * z * z * (s / (1 + s) - 0.3 * I))

    def species(x):
        ca, mg, aco3, apo4 = np.exp(x[:4])
        I = I_fixed if I_fixed is not None else np.exp(x[4])
        g1, g2, g3 = g(1, I), g(2, I), g(3, I)
        aCa, aMg = g2 * ca, g2 * mg
        ahco3 = aH * aco3 / K["co3_2"]
        ah2co3 = aH * ahco3 / K["co3_1"]
        ahpo4 = aH * apo4 / K["po4_3"]
        ah2po4 = aH * ahpo4 / K["po4_2"]
        ah3po4 = aH * ah2po4 / K["po4_1"]
        lig = {"CO3": aco3, "HCO3": ahco3, "OH": aOH, "PO4": apo4, "HPO4": ahpo4, "H2PO4": ah2po4}
        pair_lig = {"CaCO3": "CO3", "CaHCO3": "HCO3", "CaOH": "OH", "CaHPO4": "HPO4",
                    "CaH2PO4": "H2PO4", "CaPO4": "PO4", "MgPO4": "PO4", "MgHPO4": "HPO4",
                    "MgH2PO4": "H2PO4", "MgOH": "OH"}
        conc = {}
        for n, l in pair_lig.items():
            z = ION_PAIRS[n].charge
            conc[n] = Kp[n] * (aCa if n.startswith("Ca") else aMg) * lig[l] / g(z, I)
        free_c = aco3 / g2 + ahco3 / g1 + ah2co3
        free_p = apo4 / g3 + ahpo4 / g2 + ah2po4 / g1 + ah3po4
        return ca, mg, free_c, free_p, conc, I, (g1, g2, g3)

    def residual(x):
        ca, mg, free_c, free_p, conc, I, (g1, g2, g3) = species(x)
        bal = [
            np.log(ca + sum(v for n, v in conc.items() if n.startswith("Ca"))) - np.log(tot["S_Ca"]),
            np.log(mg + sum(v for n, v in conc.items() if n.startswith("Mg"))) - np.log(tot["S_Mg"]),
            np.log(free_c + conc["CaCO3"] + conc["CaHCO3"]) - np.log(tot["S_IC"]),
            np.log(free_p + sum(conc[n] for n in ("CaHPO4", "CaH2PO4", "CaPO4", "MgPO4", "MgHPO4", "MgH2PO4")))
            - np.log(tot["S_PO4"]),
        ]
        if I_fixed is None:
            # the engine's convention: the mineral ions at their thermodynamic
            # fractions of the unpaired totals, plus the charged pairs
            h = aH
            fc = K["co3_1"] * K["co3_2"] / (h * h + K["co3_1"] * h + K["co3_1"] * K["co3_2"])
            dp = h**3 + K["po4_1"] * h * h + K["po4_1"] * K["po4_2"] * h + K["po4_1"] * K["po4_2"] * K["po4_3"]
            fp = K["po4_1"] * K["po4_2"] * K["po4_3"] / dp
            fn = h / (h + K["nh"])
            I_new = I_offset + 0.5 * (4 * ca + 4 * mg + 4 * free_c * fc + 9 * free_p * fp + tot["S_NH"] * fn)
            I_new += 0.5 * sum(ION_PAIRS[n].charge ** 2 * v for n, v in conc.items())
            bal.append(x[4] - np.log(I_new))
        return bal

    x0 = [np.log(tot["S_Ca"]), np.log(tot["S_Mg"]), np.log(1e-5), np.log(1e-9)]
    if I_fixed is None:
        x0.append(np.log(0.15))
    x = fsolve(residual, x0, xtol=1e-14)
    assert np.max(np.abs(residual(x))) < 1e-11
    ca, mg, free_c, free_p, conc, I, (g1, g2, g3) = species(x)
    aco3, apo4 = np.exp(x[2]), np.exp(x[3])
    return {"a_Ca": g2 * ca, "a_Mg": g2 * mg, "a_CO3": aco3, "a_HCO3": aH * aco3 / K["co3_2"], "a_PO4": apo4}


@pytest.mark.parametrize("T", [298.15, 308.15])
@pytest.mark.parametrize("pH", [6.5, 7.8, 9.0])
def test_every_pair_at_a_given_ionic_strength(paired_at_field, T, pH):
    """The activities of the paired ions match a second solver at I = 0.1."""
    f = _fields(paired_at_field, pH=pH, T=T, I_aq=0.1)
    ref = _reference(T, pH, I_fixed=0.1)
    for name, value in ref.items():
        assert f[name] == pytest.approx(value, rel=1e-8), name


@pytest.mark.parametrize("pH", [6.5, 7.8, 9.0])
def test_every_pair_with_the_ionic_strength_solved(paired, pH):
    """With the ionic strength solved with the pairs, the activities match the
    second solver's self-consistent answer."""
    f = _fields(paired, pH=pH)
    ref = _reference(298.15, pH)
    for name, value in ref.items():
        assert f[name] == pytest.approx(value, rel=1e-8), name


def test_mineral_and_activity_field_read_one_pairing(paired):
    """A mineral's saturation index is built from the same unpaired activities
    the activity fields give."""
    f = _fields(paired)
    assert f["SI_calcite"] == pytest.approx(np.log10(f["a_Ca"] * f["a_CO3"] / 10**-8.48), rel=1e-12)


def test_pairing_lowers_every_paired_activity(unpaired, paired):
    """Pairing takes ions out of the free pool: every paired activity and both
    saturation indices fall, and an ion the block does not pair (ammonium) only
    moves through the ionic strength."""
    with_pairs, without = _fields(paired), _fields(unpaired)
    for name in ("a_Ca", "a_Mg", "a_CO3", "a_PO4", "SI_calcite", "SI_struvite"):
        assert with_pairs[name] < without[name], name


# --- the gradient -------------------------------------------------------------


@pytest.mark.parametrize("field", ["SI_calcite", "SI_struvite"])
def test_gradient_by_the_implicit_function_theorem(paired, field):
    """d SI / d state against central differences (step 1e-4 of each total)."""
    f = _evaluator(paired)
    C0 = jnp.asarray(paired.default_concentrations())
    si = jax.jit(lambda C: f(C, 298.15, 7.8, 0.1)[field].sum())
    grad = np.asarray(jax.jit(jax.grad(si))(C0))
    for i in range(len(C0)):
        step = 1e-4 * float(C0[i])
        e = np.zeros(len(C0))
        e[i] = step
        fd = (float(si(C0 + e)) - float(si(C0 - e))) / (2 * step)
        assert grad[i] == pytest.approx(fd, rel=1e-6, abs=1e-12), i


def test_gradient_in_temperature(paired):
    """d SI_calcite / dT through the pairs' enthalpies, against a central difference."""
    f = _evaluator(paired)
    C0 = jnp.asarray(paired.default_concentrations())
    si = jax.jit(lambda T: f(C0, T, 7.8, 0.1)["SI_calcite"].sum())
    fd = (float(si(308.16)) - float(si(308.14))) / 0.02
    assert float(jax.jit(jax.grad(si))(308.15)) == pytest.approx(fd, rel=1e-6)


def test_a_depleted_component_is_wholly_unpaired(paired):
    """With no calcium the magnesium pairs alone set the phosphate, and the
    gradient stays finite at the empty state."""
    C = np.array(paired.default_concentrations(), dtype=float)
    C[list(paired.species).index("S_Ca")] = 0.0
    f = _fields(paired, C=C)
    assert f["a_Ca"] == 0.0
    f = _evaluator(paired)
    g = jax.grad(lambda C: f(C, 298.15, 7.8, 0.1)["SI_struvite"].sum())(jnp.asarray(C))
    assert np.all(np.isfinite(np.asarray(g)))


def test_bicarbonate_fraction_obeys_mass_action(paired):
    """a_H a_CO3 / a_HCO3 = K2 for the new bicarbonate fraction."""
    f = _fields(paired, pH=7.8)
    K2 = float(equilibrium_constants(298.15)["co3_2"])
    assert 10**-7.8 * f["a_CO3"] / f["a_HCO3"] == pytest.approx(K2, rel=1e-12)


# --- errors -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("components", "pairs", "match"),
    [
        (_COMPONENTS + "\n      Fe: {species: S_NH, molar_mass: 1000}", ALL_PAIRS, "unknown; valid"),
        (_COMPONENTS, ["CaCO3", "CaCO3"], "duplicate ion pairs"),
        (_COMPONENTS, ["CaSO4"], "not in the library"),
        ("\n      Ca: {species: S_Ca, molar_mass: 1000}", ["CaCO3"], "needs the component"),
        (_COMPONENTS, ["CaCO3"], "in no declared pair"),
        (
            "\n      Ca: {species: S_Ca, molar_mass: 1000}\n      carbonate: {species: S_Ca, molar_mass: 1000}",
            ["CaCO3"],
            "share a species",
        ),
    ],
)
def test_schema_refuses(tmp_path, components, pairs, match):
    path = tmp_path / "m.yaml"
    path.write_text(_model_yaml("bad", components=components, pairs=pairs))
    with pytest.raises(ValueError, match=match):
        aquakin.load_model_from_file(path)


def test_undeclared_component_species_is_named(tmp_path):
    components = _COMPONENTS.replace("S_Mg", "S_Mag")
    path = tmp_path / "m.yaml"
    path.write_text(_model_yaml("bad", components=components))
    with pytest.raises(KeyError, match="ion_pairs component 'Mg' references undeclared species 'S_Mag'"):
        aquakin.load_model_from_file(path)


def test_refused_with_an_equilibrium_mineral(tmp_path):
    body = _model_yaml("eq").replace(
        "    - name: calcite\n      pKsp: 8.48\n      solid: X_calcite\n      rate_constant: {value: 1.0, units: \"1/d\"}\n",
        "    - name: calcite\n      pKsp: 8.48\n      mode: equilibrium\n      solid: X_calcite\n",
    )
    assert "mode: equilibrium" in body
    path = tmp_path / "m.yaml"
    path.write_text(body)
    with pytest.raises(ValueError, match="not supported with mode: equilibrium"):
        aquakin.load_model_from_file(path)


def test_refused_beside_speciation(tmp_path, paired):
    extra = textwrap.dedent(
        """
        speciation:
          field: pH_cb
          temperature_field: T
          temperature_units: kelvin
          totals:
            carbonate: {species: S_IC, molar_mass: 1000}
        """
    )
    path = tmp_path / "m.yaml"
    path.write_text(_model_yaml("spec", extra=textwrap.indent(extra, " " * 8)))
    with pytest.raises(ValueError, match="not supported in a model with a speciation"):
        aquakin.load_model_from_file(path)
    # The advice: fix the pH as a condition (drop the speciation block). The model
    # then loads and pairs as the block without speciation does.
    path.write_text(_model_yaml("spec_fixed_pH"))
    fixed = aquakin.load_model_from_file(path)
    assert _fields(fixed)["SI_calcite"] == pytest.approx(_fields(paired)["SI_calcite"], rel=1e-12)


def test_audit_warns_on_a_component_molar_mass(tmp_path):
    path = tmp_path / "m.yaml"
    path.write_text(_model_yaml("audit", components=_COMPONENTS.replace("S_Mg, molar_mass: 1000", "S_Mg, molar_mass: 24.3")))
    with pytest.warns(SpeciationUnitsWarning, match="ion_pairs component 'Mg'"):
        aquakin.load_model_from_file(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", SpeciationUnitsWarning)
        path.write_text(_model_yaml("clean"))
        aquakin.load_model_from_file(path)
