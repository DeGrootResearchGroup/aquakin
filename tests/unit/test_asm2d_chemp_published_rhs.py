"""``asm2d_chemp`` is ASM2d as published with its metal precipitation replaced
by two saturation-driven minerals: every process rate, coefficient and dC/dt
against ``tests/published/asm2d.py`` (Henze et al. 2000) and
``tests/published/precipitation.py`` (Kazadi Mbamba et al. 2015a, b), both
transcribed before reading the model file (#1739).

No paper publishes the combination. The ferric minerals follow the papers'
supersaturation in a bounded form of the model's own, and their rate
constants name no source, so what is checked is the equations. PARTIAL: the
precipitation at 25 degC only, for the reasons in
``test_precipitation_published_rates.py``.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from tests.published import asm2d
from tests.published import precipitation as minerals
from tests.published_rhs import RTOL, distinct_scale
from tests.unit.test_asm2d_published_rhs import ASM2D
from tests.unit.test_asm2d_published_rhs import STATES as ASM2D_STATES
from tests.unit.test_precipitation_published_rates import ENGINE_A, ENGINE_PKA

REMOVED = {"precipitation", "redissolution"}  # ASM2d's own metal processes
METAL_SPECIES = {"X_MeOH", "X_MeP"}
T_CELSIUS = 25.0
P_MOLAR_MASS = 31.0
#: g TSS per mol of each precipitate, as the model rounds the formula masses.
SOLID_MASS = {"FePO4": 150.82, "FeOH3": 106.87}
MINERALS = {"FePO4": "ferric_phosphate_crystalline", "FeOH3": "ferric_hydroxide"}

#: ASM2d's states with iron: ferric in excess, and both minerals dissolving.
#: Alkalinity is also taken low, near ASM2d's own constants for it (#1761).
STATES = [
    ({**ASM2D_STATES[0], "S_PO4": 0.03, "S_ALK": 0.15}, {"S_Fe3": 0.4, "X_FePO4": 0.05, "X_FeOH3": 0.02}, 7.0),
    ({**ASM2D_STATES[1], "S_PO4": 0.4, "S_ALK": 0.4}, {"S_Fe3": 1e-13, "X_FePO4": 0.3, "X_FeOH3": 0.5}, 7.6),
    ({**ASM2D_STATES[2], "S_PO4": 3.0}, {"S_Fe3": 1e-10, "X_FePO4": 0.2, "X_FeOH3": 0.1}, 5.4),
]


def _supersaturations(c, iron, pH):
    """sigma of each mineral, at the model's ionic strength: 0.02 mol/L plus
    the free ferric and phosphate ions."""
    fe, po4 = iron["S_Fe3"] / 1000.0, c["S_PO4"] / P_MOLAR_MASS / 1000.0

    def phosphate(I, A):
        return minerals.free_ion_activity("phosphate", -3, po4, pH, I, A, ENGINE_PKA)

    I = 0.02 + 0.5 * 9 * (fe + phosphate(0.0, ENGINE_A))
    a = {"Fe": fe * minerals.davies(3, I, ENGINE_A), "PO4": phosphate(I, ENGINE_A),
         "OH": 10.0 ** (pH - 14.0)}
    return {m: minerals.supersaturation(key, a) for m, key in MINERALS.items()}


def _published(model, params, c, iron, pH, scale):
    """The papers' process rates (by reaction name) and dC/dt."""
    rates = asm2d.rates(c, T_CELSIUS, scale=scale, **ASM2D.options)
    matrix = asm2d.stoichiometry(scale=scale, **ASM2D.stoich_options)
    out, dcdt = {}, dict.fromkeys(model.species, 0.0)

    def add(species, amount):
        dcdt[species] += amount

    for process, rate, row in zip(asm2d.PROCESSES, rates, matrix, strict=True):
        if process in REMOVED:
            continue
        out[ASM2D.processes[process]] = rate
        for species, coefficient in zip(asm2d.SPECIES, row, strict=True):
            if species not in METAL_SPECIES:
                add(ASM2D.species[species], coefficient * rate * ASM2D.scale.get(species, 1.0))
    for m, sigma in _supersaturations(c, iron, pH).items():
        k = float(params[model.param_index[f"k_{m}"]])
        r = k * iron[f"X_{m}"] * sigma / (sigma + 2.0)  # the bounded form
        out[f"{m}_precipitation"] = r
        add("S_Fe3", -r)
        add(f"X_{m}", r)
        add("XTSS", SOLID_MASS[m] * r)
        # Charge: 3 of the ferric, less phosphate's 1.5 (Table 3.1), kmol/mol.
        phosphate = 1.0 if m == "FePO4" else 0.0
        add("SPO4", -P_MOLAR_MASS * phosphate * r)
        add("SALK", -(3.0 - 1.5 * phosphate) * 1e-3 * r)
    return out, dcdt


def _model(model, params, c, iron, pH):
    values = {ASM2D.species[s]: v * ASM2D.scale.get(s, 1.0)
              for s, v in c.items() if s not in METAL_SPECIES}
    C = model.concentrations({**dict.fromkeys(model.species, 0.0), **values, **iron})
    conditions = {"T": jnp.asarray([T_CELSIUS + 273.15]), "pH": jnp.asarray([pH])}
    rates = np.asarray(model.rates(C, jnp.asarray(params), conditions, 0))
    dcdt = np.asarray(model.dCdt(C, jnp.asarray(params), conditions, 0))
    return dict(zip(model.reaction_names, rates, strict=True)), dcdt


def _check(model, state, scaled):
    c, iron, pH = state
    # The metal precipitation it drops takes its constants with it.
    scale = {n: f for n, f in distinct_scale(ASM2D).items()
             if ASM2D.parameters[n] in model.param_index} if scaled else {}
    params = np.asarray(model.default_parameters()).copy()
    for name, factor in scale.items():
        params[model.param_index[ASM2D.parameters[name]]] *= factor
    got, got_dcdt = _model(model, params, c, iron, pH)
    want, want_dcdt = _published(model, params, c, iron, pH, scale)
    assert set(got) == set(want)
    for process, rate in want.items():
        assert got[process] == pytest.approx(rate, rel=10 * RTOL), process
    expected = np.array([want_dcdt[s] for s in model.species])
    np.testing.assert_allclose(got_dcdt, expected, rtol=10 * RTOL,
                               atol=RTOL * np.abs(expected).max())


@pytest.mark.verifies(
    "asm2d_chemp",
    source="Henze et al. 2000 (ASM2d) and Kazadi Mbamba et al. 2015a (precipitation)",
    against="published_equations",
    scope="partial: the precipitation at 25 degC only; its enthalpies, solubility products and metal rate constants",
)
@pytest.mark.parametrize("scaled", [False, True], ids=["defaults", "scaled"])
@pytest.mark.parametrize("n", range(len(STATES)))
def test_asm2d_chemp_computes_asm2d_and_the_published_supersaturation(n, scaled):
    _check(aquakin.load_model("asm2d_chemp"), STATES[n], scaled)


def test_the_solids_weigh_their_formula_masses():
    Fe, P, O, H = 55.845, 30.974, 15.999, 1.008
    assert SOLID_MASS["FePO4"] == pytest.approx(Fe + P + 4 * O, abs=0.01)
    assert SOLID_MASS["FeOH3"] == pytest.approx(Fe + 3 * (O + H), abs=0.01)


def test_the_states_precipitate_and_dissolve_each_mineral():
    sigmas = [_supersaturations(*state) for state in STATES]
    for m in MINERALS:
        assert min(s[m] for s in sigmas) < 0 < max(s[m] for s in sigmas), m


@pytest.mark.parametrize(("old", "new"), [
    ("molar_mass: 31000", "molar_mass: 30000"),
    ("{count: 3, charge: 1, fraction: hydroxide}", "{count: 2, charge: 1, fraction: hydroxide}"),
    ('SALK: "(-1) * P_MW * iCharge_SPO4 - iCharge_SFe3"', 'SALK: "(-1) * iCharge_SFe3"'),
], ids=["phosphorus molar mass", "two hydroxides", "phosphate's charge dropped"])
def test_the_comparison_fails_on_a_planted_error(tmp_path, old, new):
    models = Path(aquakin.__file__).parent / "models"
    text = (models / "asm2d_chemp.yaml").read_text()
    assert text.count(old) == 1
    (tmp_path / "asm2d.yaml").write_text((models / "asm2d.yaml").read_text())
    path = tmp_path / "asm2d_chemp.yaml"
    path.write_text(text.replace(old, new))
    model = aquakin.load_model_from_file(path)
    failures = 0
    for state in STATES:
        try:
            _check(model, state, scaled=False)
        except AssertionError:
            failures += 1
    assert failures > 0
