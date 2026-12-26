"""``precipitation_equilibrium()`` when the pH comes from a ``speciation:`` block.

Forming a mineral lowers the pH it formed at, so the projected state must be at
equilibrium at its *own* pH. The references are:

- PHREEQC (IPhreeqc) for three closed waters: the same totals, equilibrium
  constants and Davies equation, an uncharged species' activity coefficient set
  to 1 (PHREEQC's default is ``log10 gamma = 0.1 I``), its ``pH 7 charge``
  start, then the minerals at saturation index 0;
- the end of the model's own relaxation in time, which solves the pH at every
  instant;
- the projection itself, which must leave its own result as it is.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin

SPECIES = ("S_Ca", "S_Mg", "S_IC", "S_PO4", "S_NH", "S_Na", "S_Cl", "X_calcite", "X_struvite", "X_brushite")
_MINERALS = {
    "calcite": (8.48, ["S_Ca, charge: 2", "S_IC, charge: 2, fraction: carbonate"]),
    "struvite": (13.26, ["S_Mg, charge: 2", "S_NH, charge: 1, fraction: ammonia", "S_PO4, charge: 3, fraction: phosphate"]),
    "brushite": (6.6, ["S_Ca, charge: 2", "S_PO4, charge: 2, fraction: hydrogen_phosphate"]),
}


def _yaml(minerals, act="davies", pH_field="pH", conditions=""):
    lines = ["model: {name: closed, version: '1.0', description: x}", "species:"]
    for name in SPECIES:
        phase = "particulate" if name.startswith("X") else "soluble"
        lines.append(f"  - {{name: {name}, units: mol/m3, default_concentration: 0.0, phase: {phase}}}")
    shared = "\n  ionic_strength_field: I_aq" if act != "none" else ""
    lines.append(f"""conditions:
  - {{name: T, units: K, default: 298.15}}{conditions}
clip_negative_states: true
speciation:
  temperature_units: kelvin
  activity_model: {act}{shared}
  totals:
    carbonate: {{species: S_IC, molar_mass: 1000}}
    phosphate: {{species: S_PO4, molar_mass: 1000}}
    ammonia: {{species: S_NH, molar_mass: 1000}}
  strong_cations:
    - {{species: S_Ca, molar_mass: 1000, charge: 2}}
    - {{species: S_Mg, molar_mass: 1000, charge: 2}}
    - {{species: S_Na, molar_mass: 1000, charge: 1}}
  strong_anions:
    - {{species: S_Cl, molar_mass: 1000, charge: 1}}
precipitation:
  pH_field: {pH_field}
  temperature_units: kelvin
  activity_model: {act}{shared}
  minerals:""")
    reactions = ["reactions:"]
    for name in minerals:
        pKsp, ions = _MINERALS[name]
        lines.append(f"    - {{name: {name}, pKsp: {pKsp}, mode: equilibrium, solid: X_{name}, ions: [")
        lines.append(", ".join(f"{{species: {ion}, count: 1, molar_mass: 1000}}" for ion in ions) + "]}")
        consumed = ", ".join(f"{ion.split(',')[0]}: -1" for ion in ions)
        reactions.append(
            f"  - {{name: r_{name}, rate: 'k*({{Xeq_{name}}} - [X_{name}])', "
            f"parameters: {{k: {{value: 10.0, units: 1/d}}}}, stoichiometry: {{X_{name}: 1, {consumed}}}}}"
        )
    return "\n".join(lines + reactions) + "\n"


def _load(folder, *args, **kwargs):
    path = folder / "m.yaml"
    path.write_text(_yaml(*args, **kwargs))
    return aquakin.load_model_from_file(path)


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    """``get(minerals) -> (model, project, pH_of)``, each built once."""
    built = {}

    def get(minerals):
        if minerals not in built:
            model = _load(tmp_path_factory.mktemp("closed"), minerals)

            def fields(T):
                return {"T": jnp.reshape(T, (1,))}

            @jax.jit
            def project(C, T):
                return model.precipitation_equilibrium_fn(C, fields(T), 0)

            @jax.jit
            def pH_of(C, T):
                return model.derived_condition_fn(C, None, fields(T), 0)["pH"].ravel()[0]

            built[minerals] = (model, project, pH_of)
        return built[minerals]

    return get


def _water(**totals):
    return jnp.asarray([totals.get(name.split("_")[1], 0.0) for name in SPECIES], dtype=float)


# (minerals, water in mol/m3, pH and each mineral's amount from PHREEQC), 25 degC.
WATERS = {
    "calcite and brushite share calcium": (
        ("calcite", "brushite"), dict(Ca=10.0, IC=6.0, PO4=6.0, Na=24.0, Cl=20.0), 9.7384, (5.8972, 3.7130)),
    "struvite and brushite share phosphate": (
        ("struvite", "brushite"), dict(Ca=8.0, Mg=8.0, PO4=12.0, NH=30.0, Na=20.0, Cl=50.0), 7.9818, (7.0672, 4.5280)),
    "brushite alone of the two": (
        ("struvite", "brushite"), dict(Ca=6.0, Mg=4.0, IC=8.0, PO4=6.0, NH=25.0, Na=10.0, Cl=45.0), 5.8096, (0.0, 1.5893)),
}
SHARED_ION = [name for name in WATERS if "share" in name]


@pytest.mark.parametrize("name", WATERS)
def test_projection_matches_phreeqc(models, name):
    """pH and both amounts. The two codes' Debye-Hückel A and molal/molar scales
    differ slightly: 0.005 in pH and 0.5 % in an amount."""
    minerals, water, pH, amounts = WATERS[name]
    _, project, pH_of = models(minerals)
    C = project(_water(**water), 298.15)
    assert float(pH_of(C, 298.15)) == pytest.approx(pH, abs=0.005)
    for mineral, amount in zip(minerals, amounts, strict=True):
        assert float(C[SPECIES.index(f"X_{mineral}")]) == pytest.approx(amount, rel=5e-3, abs=1e-9)


@pytest.mark.parametrize("name", WATERS)
def test_projecting_twice_changes_nothing(models, name):
    minerals, water, *_ = WATERS[name]
    _, project, _ = models(minerals)
    once = project(_water(**water), 298.15)
    np.testing.assert_allclose(project(once, 298.15), once, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("name", SHARED_ION)
def test_projection_is_where_the_relaxation_ends(models, name):
    """50 time constants of the reactions that pull each solid to its
    equilibrium at the instantaneous pH."""
    minerals, water, *_ = WATERS[name]
    model, project, _ = models(minerals)
    C0 = _water(**water)
    end = aquakin.BatchReactor(model, model.default_conditions()).solve(
        C0, t_span=(0.0, 5.0), t_eval=jnp.array([5.0])
    )
    np.testing.assert_allclose(end.C[-1], project(C0, 298.15), rtol=1e-6, atol=1e-7)


def test_solids_that_dissolve_reach_the_same_equilibrium(models):
    """An acid water over brushite: the pH a trial leads to *rises* with the
    trial pH, so the answer is not between a trial and its result. The answer
    must not depend on how much of the calcium and phosphate starts as solid."""
    _, project, pH_of = models(("calcite", "brushite"))
    dissolved = _water(Ca=300.04, PO4=300.0, Cl=0.11)
    solid = _water(Ca=0.04, Cl=0.11).at[SPECIES.index("X_brushite")].set(300.0)
    a, b = project(dissolved, 298.15), project(solid, 298.15)
    assert float(pH_of(solid, 298.15)) < 5.0 < 8.0 < float(pH_of(b, 298.15))
    np.testing.assert_allclose(b, a, rtol=1e-8, atol=1e-10)


def test_random_waters_agree_with_their_own_ph(models):
    """200 waters with and without solids: none is refused, mass is conserved and
    projecting the answer again leaves it."""
    _, project, _ = models(("struvite", "brushite"))
    rng = np.random.default_rng(4)
    C = 10.0 ** rng.uniform(-1.0, 1.7, (200, len(SPECIES)))
    C[:, 7:] *= rng.random((200, 3)) < 0.5
    T = rng.uniform(278.0, 328.0, 200)
    once = np.asarray(jax.vmap(project)(jnp.asarray(C), jnp.asarray(T)))
    again = np.asarray(jax.vmap(project)(jnp.asarray(once), jnp.asarray(T)))
    assert np.sum(np.all(once[:, 8:] > 1e-3, axis=1)) > 10  # both present in some
    np.testing.assert_allclose(again, once, rtol=1e-7, atol=1e-8)
    formula = np.array([[0, 1, 0, 1, 1], [1, 0, 0, 1, 0]])
    np.testing.assert_allclose(once[:, :5] + once[:, 8:] @ formula, C[:, :5] + C[:, 8:] @ formula, rtol=1e-12)


def test_gradient_includes_the_ph_shift(models):
    """d(struvite)/d(each total and T), reverse mode, against central differences."""
    minerals, water, *_ = WATERS["struvite and brushite share phosphate"]
    _, project, _ = models(minerals)
    i = SPECIES.index("X_struvite")
    x0 = np.append(np.asarray(_water(**water)), 298.15)

    @jax.jit
    def struvite(x):
        return project(x[:-1], x[-1])[i]

    gradient = np.asarray(jax.jit(jax.grad(struvite))(jnp.asarray(x0)))
    for j in np.flatnonzero(x0):
        step = np.zeros(x0.size)
        step[j] = 1e-4 * x0[j]
        difference = (float(struvite(x0 + step)) - float(struvite(x0 - step))) / (2 * step[j])
        assert gradient[j] == pytest.approx(difference, rel=1e-5, abs=1e-8), j


def test_without_an_activity_model(tmp_path):
    """No ionic strength is shared: the pH is the one unknown. The gradient is
    finite and right for the calcium."""
    model = _load(tmp_path, ("calcite",), act="none")
    C0 = _water(Ca=3.0, IC=5.5, Na=1.0, Cl=1.5)
    i, conditions = SPECIES.index("X_calcite"), model.default_conditions()

    @jax.jit
    def calcite(C):
        return model.precipitation_equilibrium(C, conditions)

    once = calcite(C0)
    assert 0.1 < float(once[i]) < 2.0
    np.testing.assert_allclose(calcite(once), once, rtol=1e-9, atol=1e-11)
    slope = float(jax.jit(jax.grad(lambda C: calcite(C)[i]))(C0)[0])
    step = jnp.zeros(len(SPECIES)).at[0].set(1e-4)
    assert slope == pytest.approx(float(calcite(C0 + step)[i] - calcite(C0 - step)[i]) / 2e-4, rel=1e-6)


def test_minerals_at_a_fixed_ph_beside_a_speciation_block(tmp_path):
    """Minerals that read a pH given as a condition are solved at that pH,
    whatever the speciation block makes of the state."""
    model = _load(tmp_path, ("calcite",), act="none", pH_field="pH_set",
                  conditions="\n  - {name: pH_set, default: 8.0}")
    C = model.precipitation_equilibrium(_water(Ca=3.0, IC=5.5, Na=1.0, Cl=1.5))
    h, k1, k2 = 1e-8, 10.0**-6.35, 10.0**-10.33
    fraction = k1 * k2 / (h * h + k1 * h + k1 * k2)
    ca, ic = float(C[0]) / 1e3, float(C[2]) / 1e3
    assert np.log10(ca * ic * fraction) == pytest.approx(-8.48, abs=1e-8)
    assert float(C[SPECIES.index("X_calcite")]) > 0.1
