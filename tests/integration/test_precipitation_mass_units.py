"""Precipitation on mass-based species (#1477).

A mineral's ions and solid may be in different units (Ca in g/m3, inorganic C
in g/m3, calcite in g/m3). The ion ``molar_mass`` and the mineral's
``solid_molar_mass`` take each state to mol/L, so one formula unit of solid
consumes ``count * molar_mass / solid_molar_mass`` units of each ion's state.
The same water written in mol/m3 and in mass units must give the same moles
in every mode, and conserve them.
"""

import jax
import numpy as np
import pytest

import aquakin

# Molecular weights (g/mol) of the calcite water's species.
_MW = {"S_Ca": 40.078, "S_IC": 12.011, "X_calcite": 100.09}

_TEMPLATE = """
model: {{name: {name}, version: "1", description: x}}
species:
  - {{name: S_Ca, default_concentration: {ca}, units: "{u}", phase: soluble}}
  - {{name: S_IC, default_concentration: {ic}, units: "{u}", phase: soluble}}
  - {{name: X_calcite, default_concentration: {x}, units: "{u}", phase: particulate}}
conditions:
  - {{name: T, units: "K", default: 298.15}}
  - {{name: pH, units: "-", default: 8.0}}
clip_negative_states: true
precipitation:
  pH_field: pH
  temperature_field: T
  temperature_units: kelvin
  activity_model: davies
  minerals:
    - name: calcite
      pKsp: 8.48
      {mode}
      solid: X_calcite
      {solid_mm}
      ions:
        - {{species: S_Ca, molar_mass: {mm_ca}, count: 1, charge: 2}}
        - {{species: S_IC, molar_mass: {mm_ic}, count: 1, charge: 2, fraction: carbonate}}
{reactions}
"""

_RELAX = """
parameters:
  k_relax: {value: 100.0, units: "1/d"}
reactions:
  - name: relax
    rate: "k_relax * ({Xeq_calcite} - [X_calcite])"
    stoichiometry: {X_calcite: 1.0}
"""


def _calcite(directory, *, mass: bool, equilibrium: bool, solid_mm: bool = True):
    """The calcite water (5 mol/m3 Ca and inorganic C, a 1e-3 mol/m3 seed),
    in mol/m3 or in g/m3 with molecular-weight molar masses."""
    mol = {"S_Ca": 5.0, "S_IC": 5.0, "X_calcite": 1.0e-3}
    scale = _MW if mass else dict.fromkeys(_MW, 1.0)
    fields = {
        "name": f"calcite_{'mass' if mass else 'mol'}_{'eq' if equilibrium else 'kin'}",
        "ca": mol["S_Ca"] * scale["S_Ca"],
        "ic": mol["S_IC"] * scale["S_IC"],
        "x": mol["X_calcite"] * scale["X_calcite"],
        "u": "g/m3" if mass else "mol/m3",
        "mm_ca": 1000.0 * scale["S_Ca"],
        "mm_ic": 1000.0 * scale["S_IC"],
        "solid_mm": f"solid_molar_mass: {1000.0 * scale['X_calcite']}" if solid_mm else "",
        "mode": "mode: equilibrium"
        if equilibrium
        else 'order: 2\n      rate_constant: {value: 50.0, units: "1/d"}',
        "reactions": _RELAX if equilibrium else "",
    }
    path = directory / f"{fields['name']}.yaml"
    path.write_text(_TEMPLATE.format(**fields))
    return aquakin.load_model_from_file(str(path))


@pytest.fixture(scope="module")
def calcite(tmp_path_factory):
    """The calcite water as each of the four models ``(mass, equilibrium)``,
    built once so their solves compile once."""
    directory = tmp_path_factory.mktemp("calcite")
    return {
        (mass, eq): _calcite(directory, mass=mass, equilibrium=eq)
        for mass in (False, True)
        for eq in (False, True)
    }


def _moles(model, C, mass: bool):
    """A state of the calcite water in mol/m3, ordered as the species are."""
    C = np.asarray(C)
    if not mass:
        return C
    return np.array([C[model.species_index[s]] / _MW[s] for s in model.species])


def test_auto_derived_reaction_consumes_ions_in_their_own_units(calcite):
    # One g of calcite (1/100.09 mol) takes 40.078/100.09 g of Ca and
    # 12.011/100.09 g of C, not one g of each.
    model = calcite[True, False]
    row = np.asarray(model.stoich_matrix)[0]
    si = model.species_index
    assert row[si["X_calcite"]] == 1.0
    assert row[si["S_Ca"]] == pytest.approx(-40.078 / 100.09, rel=1e-12)
    assert row[si["S_IC"]] == pytest.approx(-12.011 / 100.09, rel=1e-12)


def test_shared_units_keep_the_integer_counts(tmp_path):
    # Ions and solid all in mol/m3: the coefficients are exactly -count, +1.
    model = _calcite(tmp_path, mass=False, equilibrium=False, solid_mm=False)
    row = np.asarray(model.stoich_matrix)[0]
    si = model.species_index
    assert (row[si["S_Ca"]], row[si["S_IC"]], row[si["X_calcite"]]) == (-1.0, -1.0, 1.0)


def test_kinetic_mass_model_matches_the_molar_one_and_conserves(calcite):
    finals = {}
    for mass in (False, True):
        model = calcite[mass, False]
        cond = model.default_conditions()
        sol = aquakin.BatchReactor(model, cond).solve(model.concentrations(), t_span=(0.0, 50.0))
        finals[mass] = _moles(model, sol.C[-1], mass)
    ca, ic, x = finals[True]
    # Most of the 5 mol/m3 precipitates; the mass model used to form 0.58.
    assert x > 4.0
    np.testing.assert_allclose(finals[True], finals[False], rtol=1e-5)
    assert ca + x == pytest.approx(5.001, rel=1e-9)
    assert ic + x == pytest.approx(5.001, rel=1e-9)


def test_equilibrium_mass_model_matches_the_molar_one_and_conserves(calcite):
    projected = {}
    for mass in (False, True):
        model = calcite[mass, True]
        C = model.precipitation_equilibrium(model.concentrations(), model.default_conditions())
        projected[mass] = _moles(model, C, mass)
    ca, ic, x = projected[True]
    assert x > 4.0
    np.testing.assert_allclose(projected[True], projected[False], rtol=1e-9)
    assert ca + x == pytest.approx(5.001, rel=1e-12)
    assert ic + x == pytest.approx(5.001, rel=1e-12)


def test_a_mass_model_relaxes_to_the_equilibrium_amount_in_its_own_unit(calcite):
    """``{Xeq_calcite}`` is in the solid's unit: at the rate 100 (Xeq - X) the model
    in g/m3 ends with the moles of calcite that the projection onto equilibrium
    gives, and starts at 100.09 times the molar model's rate."""
    rates = {}
    for mass in (False, True):
        model = calcite[mass, True]
        C, cond = model.concentrations(), model.default_conditions()
        change = model.dCdt(C, model.default_parameters(), cond.fields, 0)
        rates[mass] = float(change[model.species_index["X_calcite"]])
    projected = model.precipitation_equilibrium(C, cond)
    x = model.species_index["X_calcite"]
    assert rates[True] == pytest.approx(100.0 * float(projected[x] - C[x]), rel=1e-9)
    assert rates[True] == pytest.approx(_MW["X_calcite"] * rates[False], rel=1e-9)


def test_equilibrium_gradient_in_mass_units_is_the_molar_one_rescaled(calcite):
    # d(Xeq in g/m3)/d(Ca in g/m3) = (100.09 / 40.078) * d(Xeq in mol)/d(Ca in mol):
    # a second route (the molar model) checks the value, not only finiteness.
    grads = {}
    for mass in (False, True):
        model = calcite[mass, True]
        cond = model.default_conditions()
        i_ca, i_x = model.species_index["S_Ca"], model.species_index["X_calcite"]

        def solid(ca, model=model, cond=cond, i_ca=i_ca, i_x=i_x):
            C = model.concentrations().at[i_ca].set(ca)
            return model.precipitation_equilibrium(C, cond)[i_x]

        grads[mass] = float(jax.jit(jax.grad(solid))(model.concentrations()[i_ca]))
    assert np.isfinite(grads[False]) and grads[False] > 0.0
    assert grads[True] == pytest.approx(grads[False] * 100.09 / 40.078, rel=1e-6)


#: Ions and solid on different molar scales (#1633): ``(ion units, ion
#: molar_mass, solid units, mol/m3 per unit of ion state, per unit of solid)``.
_MIXED_SCALES = {
    "kmol ions, mol solid": ("kmol/m3", 1.0, "mol/m3", 1000.0, 1.0),
    "mol ions, kmol solid": ("mol/m3", 1000.0, "kmol/m3", 1.0, 1000.0),
}


def _mixed_scale_calcite(directory, case: str, *, equilibrium: bool):
    """The calcite water of :func:`_calcite` with its ions and its solid on the
    molar scales of ``_MIXED_SCALES[case]``, and no ``solid_molar_mass``."""
    ion_units, mm, solid_units, ion_scale, solid_scale = _MIXED_SCALES[case]
    name = f"calcite_{case.replace(' ', '_').replace(',', '')}_{'eq' if equilibrium else 'kin'}"
    text = _TEMPLATE.format(
        name=name,
        ca=5.0 / ion_scale,
        ic=5.0 / ion_scale,
        x=1.0e-3 / solid_scale,
        u="UNITS",
        mm_ca=mm,
        mm_ic=mm,
        solid_mm="",
        mode="mode: equilibrium"
        if equilibrium
        else 'order: 2\n      rate_constant: {value: 50.0, units: "1/d"}',
        reactions=_RELAX if equilibrium else "",
    )
    text = text.replace('units: "UNITS", phase: soluble', f'units: "{ion_units}", phase: soluble')
    text = text.replace('units: "UNITS", phase: particulate', f'units: "{solid_units}", phase: particulate')
    path = directory / f"{name}.yaml"
    path.write_text(text)
    scale = np.array([ion_scale, ion_scale, solid_scale])
    return aquakin.load_model_from_file(str(path)), scale


@pytest.mark.parametrize("case", list(_MIXED_SCALES))
def test_a_molar_solid_on_another_scale_than_its_ions_conserves_the_moles(
    tmp_path, calcite, case
):
    """A molar solid takes its factor from its own units, not its ions' (#1633).

    Ions in kmol/m3 and calcite in mol/m3 (or the reverse), with no
    ``solid_molar_mass``, precipitate the same moles as the water written in
    mol/m3 throughout, and keep the calcium. The solid used to get the ions'
    factor: 5.001 mol/m3 of calcium fell to 0.97 (or rose to 4037)."""
    for equilibrium in (False, True):
        model, scale = _mixed_scale_calcite(tmp_path, case, equilibrium=equilibrium)
        reference = calcite[False, equilibrium]
        if equilibrium:
            final = model.precipitation_equilibrium(model.concentrations(), model.default_conditions())
            expected = reference.precipitation_equilibrium(
                reference.concentrations(), reference.default_conditions()
            )
            rtol = 1e-9  # the same algebraic projection, in other units
        else:
            final = aquakin.BatchReactor(model, model.default_conditions()).solve(
                model.concentrations(), t_span=(0.0, 50.0)
            ).C[-1]
            expected = aquakin.BatchReactor(reference, reference.default_conditions()).solve(
                reference.concentrations(), t_span=(0.0, 50.0)
            ).C[-1]
            rtol = 1e-5  # two adaptive solves at rtol 1e-6, as the mass-unit test above
        ca, ic, x = np.asarray(final) * scale
        assert x > 4.0
        np.testing.assert_allclose([ca, ic, x], np.asarray(expected), rtol=rtol)
        assert ca + x == pytest.approx(5.001, rel=1e-9)
        assert ic + x == pytest.approx(5.001, rel=1e-9)


@pytest.mark.parametrize("equilibrium", [False, True])
def test_mixed_ion_units_without_a_solid_molar_mass_are_refused(tmp_path, equilibrium):
    with pytest.raises(ValueError, match=r"mineral 'calcite'.*Give solid_molar_mass"):
        _calcite(tmp_path, mass=True, equilibrium=equilibrium, solid_mm=False)


def test_a_mineral_with_no_state_backed_ion_needs_its_solid_molar_mass(tmp_path):
    body = """
model: {name: hydroxide_only, version: "1", description: x}
species:
  - {name: A, default_concentration: 1.0, units: "mol/m3", phase: soluble}
  - {name: X_s, default_concentration: 0.1, units: "mol/m3", phase: particulate}
conditions:
  - {name: T, units: "K", default: 298.15}
  - {name: pH, units: "-", default: 8.0}
clip_negative_states: true
precipitation:
  pH_field: pH
  temperature_field: T
  temperature_units: kelvin
  minerals:
    - name: water_solid
      pKsp: 14.0
      solid: X_s
      rate_constant: {value: 1.0, units: "1/d"}
      ions:
        - {count: 1, charge: 1, fraction: proton}
        - {count: 1, charge: 1, fraction: hydroxide}
"""
    path = tmp_path / "m.yaml"
    path.write_text(body)
    with pytest.raises(ValueError, match="are none \\(no ion has a state\\)"):
        aquakin.load_model_from_file(str(path))
    path.write_text(body.replace("solid: X_s\n", "solid: X_s\n      solid_molar_mass: 1000\n"))
    model = aquakin.load_model_from_file(str(path))
    assert np.asarray(model.stoich_matrix)[0, model.species_index["X_s"]] == 1.0
