"""The ``precipitation.activities:`` fields: free-ion activities a rate can read.

Each field is one ion's free activity at the current state, computed as a
mineral's ion is (``activity_per_total``). The checks hold whatever the
dissociation constants are, so they test the machinery rather than restate it:

- mass action in activities: ``a_H * a_HPO4 / a_H2PO4 = K2`` and
  ``a_H * a_PO4 / a_HPO4 = K3`` at the solution temperature;
- with no activity model, the forms of phosphate sum to its total
  (``[H3PO4]`` from ``K1`` closes the sum);
- the fields are read-only: declaring them changes no saturation index;
- a mineral built on the new ``hydrogen_phosphate`` fraction has the
  saturation index its ions' activity fields give;
- the derivative of a field by its species total is the closed form.
"""

import textwrap
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.core.ph_solver import equilibrium_constants
from aquakin.schema.model_spec import SpeciationUnitsWarning

T_K = 298.15

_PROBES = """
    activities:
      - {name: a_H2PO4, species: S_PO4, molar_mass: 1000, charge: 1, fraction: dihydrogen_phosphate}
      - {name: a_HPO4, species: S_PO4, molar_mass: 1000, charge: 2, fraction: hydrogen_phosphate}
      - {name: a_PO4, species: S_PO4, molar_mass: 1000, charge: 3, fraction: phosphate}
      - {name: a_Ca, species: S_Ca, molar_mass: 1000, charge: 2}
"""


def _model_yaml(activity_model: str, probes: bool) -> str:
    """Calcium and phosphate with a DCPD-like mineral (CaHPO4, pKsp 6.6) built on
    the hydrogen_phosphate fraction, the same solid written as Ca + PO4 + H
    (``dcpd_h``, no reaction: its fields only), and the activity probes when asked."""
    return textwrap.dedent(
        f"""
        model: {{name: probe_{activity_model}_{int(probes)}, version: "1.0", description: x}}
        species:
          - {{name: S_Ca, units: mol/m3, default_concentration: 2.0, phase: soluble}}
          - {{name: S_PO4, units: mol/m3, default_concentration: 1.5, phase: soluble}}
          - {{name: X_dcpd, units: mol/m3, default_concentration: 1.0e-3, phase: particulate}}
        conditions:
          - {{name: T, units: K, default: {T_K}}}
          - {{name: pH, default: 6.8}}
        clip_negative_states: true
        precipitation:
          temperature_field: T
          temperature_units: kelvin
          activity_model: {activity_model}
          ionic_strength_offset: 0.05
          minerals:
            - name: dcpd
              pKsp: 6.6
              order: 2
              solid: X_dcpd
              rate_constant: {{value: 1.0, units: "1/d"}}
              ions:
                - {{species: S_Ca, molar_mass: 1000, count: 1, charge: 2}}
                - {{species: S_PO4, molar_mass: 1000, count: 1, charge: 2, fraction: hydrogen_phosphate}}
            - name: dcpd_h
              pKsp: 19.0
              order: 2
              ions:
                - {{species: S_Ca, molar_mass: 1000, count: 1, charge: 2}}
                - {{species: S_PO4, molar_mass: 1000, count: 1, charge: 3, fraction: phosphate}}
                - {{count: 1, charge: 1, fraction: proton}}
        """
    ) + (textwrap.indent(textwrap.dedent(_PROBES), "  ") if probes else "")


def _load(tmp_path_factory, body: str):
    path = tmp_path_factory.mktemp("models") / "m.yaml"
    path.write_text(body)
    return aquakin.load_model_from_file(path)


@pytest.fixture(scope="module")
def davies(tmp_path_factory):
    return _load(tmp_path_factory, _model_yaml("davies", probes=True))


@pytest.fixture(scope="module")
def davies_without_probes(tmp_path_factory):
    return _load(tmp_path_factory, _model_yaml("davies", probes=False))


@pytest.fixture(scope="module")
def ideal(tmp_path_factory):
    return _load(tmp_path_factory, _model_yaml("none", probes=True))


def _fields(model, pH, C=None):
    C = jnp.asarray(model.default_concentrations() if C is None else C)
    conditions = {"T": jnp.array([T_K]), "pH": jnp.array([pH])}
    out = model.derived_condition_fn(C, model.default_parameters(), conditions, 0)
    return {k: float(jnp.ravel(v)[0]) for k, v in out.items()}


@pytest.mark.parametrize("pH", [5.5, 6.8, 8.0])
def test_phosphate_activities_obey_mass_action(davies, pH):
    """a_H a_HPO4 / a_H2PO4 = K2 and a_H a_PO4 / a_HPO4 = K3, in activities."""
    f = _fields(davies, pH)
    K = equilibrium_constants(T_K)
    h = 10.0**-pH
    assert h * f["a_HPO4"] / f["a_H2PO4"] == pytest.approx(float(K["po4_2"]), rel=1e-12)
    assert h * f["a_PO4"] / f["a_HPO4"] == pytest.approx(float(K["po4_3"]), rel=1e-12)


@pytest.mark.parametrize("pH", [5.5, 6.8, 8.0])
def test_ideal_phosphate_forms_sum_to_the_total(ideal, pH):
    """Without an activity model the forms are concentrations that close the total,
    and a free ion's field is its total."""
    f = _fields(ideal, pH)
    K = equilibrium_constants(T_K)
    h = 10.0**-pH
    h3po4 = h * f["a_H2PO4"] / float(K["po4_1"])
    total = 1.5e-3  # mol/L
    assert f["a_PO4"] + f["a_HPO4"] + f["a_H2PO4"] + h3po4 == pytest.approx(total, rel=1e-12)
    assert f["a_Ca"] == pytest.approx(2.0e-3, rel=1e-15)


def test_activity_fields_change_no_saturation_index(davies, davies_without_probes):
    """Declaring activities leaves every SI_ / R_ bit-identical (they add no ionic strength)."""
    with_probes = _fields(davies, 6.8)
    without = _fields(davies_without_probes, 6.8)
    assert set(without) == {"SI_dcpd", "R_dcpd", "SI_dcpd_h", "R_dcpd_h"}
    for name, value in without.items():
        assert with_probes[name] == value


@pytest.mark.parametrize("pH", [5.5, 6.8, 8.0])
def test_hydrogen_phosphate_mineral_reads_the_same_activities(davies, pH):
    """A mineral on the hydrogen_phosphate fraction: SI = log10(a_Ca a_HPO4 / Ksp)."""
    f = _fields(davies, pH)
    expected = np.log10(f["a_Ca"] * f["a_HPO4"] / 10.0**-6.6)
    assert f["SI_dcpd"] == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("pH", [5.5, 6.8, 8.0])
def test_proton_ion_is_the_ph_activity(davies, pH):
    """A mineral with a proton ion: SI = log10(a_Ca a_PO4 10^-pH / Ksp)."""
    f = _fields(davies, pH)
    expected = np.log10(f["a_Ca"] * f["a_PO4"] * 10.0**-pH / 10.0**-19.0)
    assert f["SI_dcpd_h"] == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_activity_field_gradient_is_the_closed_form(ideal):
    """Ideal activities are linear in the total: d a_H2PO4 / d S_PO4 = a_H2PO4 / S_PO4."""
    i_po4 = list(ideal.species).index("S_PO4")
    C0 = jnp.asarray(ideal.default_concentrations())
    conditions = {"T": jnp.array([T_K]), "pH": jnp.array([6.8])}

    def a_h2po4(C):
        out = ideal.derived_condition_fn(C, ideal.default_parameters(), conditions, 0)
        return jnp.ravel(out["a_H2PO4"])[0]

    grad = jax.grad(a_h2po4)(C0)
    assert float(grad[i_po4]) == pytest.approx(float(a_h2po4(C0)) / 1.5, rel=1e-12)
    assert float(grad[list(ideal.species).index("S_Ca")]) == 0.0


def _with_activities(entries: str) -> str:
    return _model_yaml("davies", probes=False) + textwrap.indent(
        textwrap.dedent("activities:\n" + entries), "  "
    )


@pytest.mark.parametrize(
    ("entries", "error", "match"),
    [
        (
            "  - {name: a_X, species: S_PO4, charge: 1}\n  - {name: a_X, species: S_Ca, charge: 2}\n",
            ValueError,
            "duplicate precipitation activity names",
        ),
        ("  - {name: a-X, species: S_PO4, charge: 1}\n", ValueError, "is not an identifier"),
        (
            "  - {name: a_OH, species: S_PO4, charge: 1, fraction: hydroxide}\n",
            ValueError,
            "have no species total",
        ),
        ("  - {name: a_X, species: S_Nope, charge: 1}\n", KeyError, "undeclared species 'S_Nope'"),
        ("  - {name: SI_dcpd, species: S_Ca, molar_mass: 1000, charge: 2}\n", ValueError, "collide"),
    ],
)
def test_invalid_activities_are_refused(tmp_path, entries, error, match):
    """Each invalid activities: entry is refused at load, by message."""
    path = tmp_path / "m.yaml"
    path.write_text(_with_activities(entries))
    with pytest.raises(error, match=match):
        aquakin.load_model_from_file(path)


def test_activity_molar_mass_is_audited(tmp_path):
    """A molar_mass that does not match the species' units warns, as a mineral ion's does."""
    path = tmp_path / "m.yaml"
    path.write_text(
        _with_activities(
            "  - {name: a_Ca, species: S_Ca, molar_mass: 40.08, charge: 2}\n"
        )
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        aquakin.load_model_from_file(path)
    messages = [str(w.message) for w in caught if issubclass(w.category, SpeciationUnitsWarning)]
    assert any("precipitation activity 'a_Ca'" in m for m in messages), messages
