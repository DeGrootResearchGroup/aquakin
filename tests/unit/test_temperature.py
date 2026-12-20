"""Tests for the Arrhenius-style parameter temperature correction."""

import math

import jax
import jax.numpy as jnp
import pytest

import aquakin

_TNET = """
model:
  name: ttest
  version: "1.0"
  description: "temperature correction test"
species:
  - {name: A, units: mol/L, default_concentration: 1.0}
  - {name: B, units: mol/L, default_concentration: 0.0}
conditions:
  - {name: T, units: K, description: "temperature K", default: 293.15}
parameters:
  k:
    value: 2.0
    temperature: {theta: 1.1, ref_T: 293.15}
reactions:
  - name: decay
    rate: "k * [A]"
    parameters: {}
    stoichiometry: {A: -1, B: 1}
"""


def _load(text, tmp_path, name="t.yaml"):
    p = tmp_path / name
    p.write_text(text)
    return aquakin.load_model_from_file(str(p))


def _rate(net, T):
    C = net.default_concentrations()
    p = net.default_parameters()
    return float(net.rates(C, p, {"T": jnp.array([float(T)])}, 0)[0])


def test_unity_at_reference_temperature(tmp_path):
    net = _load(_TNET, tmp_path)
    assert len(net.temperature_corrections) == 1
    # At ref_T the correction is exactly 1: rate = k * [A] = 2.0.
    assert _rate(net, 293.15) == pytest.approx(2.0, rel=1e-12)


def test_arrhenius_scaling(tmp_path):
    net = _load(_TNET, tmp_path)
    assert _rate(net, 303.15) == pytest.approx(2.0 * 1.1 ** 10, rel=1e-9)
    assert _rate(net, 283.15) == pytest.approx(2.0 * 1.1 ** -10, rel=1e-9)


def test_correction_is_differentiable(tmp_path):
    net = _load(_TNET, tmp_path)
    C = net.default_concentrations()
    p = net.default_parameters()
    g = jax.grad(lambda T: net.rates(C, p, {"T": jnp.array([T])}, 0)[0])(300.0)
    assert jnp.isfinite(g)
    # d/dT [k*theta^(T-ref)] = rate * ln(theta); check the analytic value.
    expected = _rate(net, 300.0) * math.log(1.1)
    assert float(g) == pytest.approx(expected, rel=1e-6)


def test_stoichiometry_untouched_by_temperature(tmp_path):
    """The correction is confined to rate constants; compute_stoich is unaffected
    by temperature (it has no T argument and uses the raw parameters)."""
    net = _load(_TNET, tmp_path)
    s = net.compute_stoich(net.default_parameters())
    assert s.shape == (1, 2)
    assert float(s[0, net.species_index["A"]]) == pytest.approx(-1.0)


def test_negative_theta_rejected(tmp_path):
    bad = _TNET.replace("theta: 1.1", "theta: -1.0")
    with pytest.raises(ValueError, match=r"temperature\.theta must be > 0"):
        _load(bad, tmp_path, name="bad.yaml")


def test_model_without_temperature_unaffected():
    """A model with no temperature specs has no corrections (back-compat)."""
    # A shipped model with no temperature spec.
    n = aquakin.load_model("uv_h2o2")
    assert n.temperature_corrections == []


# --- ASM1 (shipped model) -------------------------------------------------

def test_asm1_unchanged_at_reference():
    """At the default 20 °C condition the ASM1 rates are identical to the
    uncorrected values (the correction is unity)."""
    net = aquakin.load_model("asm1")
    assert len(net.temperature_corrections) == 6
    C = net.concentrations(SS=10.0, SO=2.0, XB_H=2000.0)
    p = net.default_parameters()
    r = net.rates(C, p, {"T": jnp.array([293.15])}, 0)
    # Recompute the heterotroph aerobic growth by hand at 20 °C (theta^0 = 1).
    muH = float(p[net.parameters.index("muH")])
    KS = float(p[net.parameters.index("KS")])
    KOH = float(p[net.parameters.index("KOH")])
    # Textbook ASM1 heterotroph growth: no ammonia (N-source) availability switch.
    expect = (muH * 10.0 / (KS + 10.0) * 2.0 / (KOH + 2.0) * 2000.0)
    assert float(r[0]) == pytest.approx(expect, rel=1e-9)


def test_asm1_nitrification_slows_in_the_cold():
    """Autotroph growth (nitrification) is the most temperature-sensitive: at
    10 °C it drops to ~36% of the 20 °C rate (theta_muA^-10)."""
    net = aquakin.load_model("asm1")
    C = net.concentrations(SO=2.0, SNH=5.0, XB_A=150.0)
    p = net.default_parameters()
    i = net.reaction_names.index("aerobic_growth_autotrophs")
    r20 = float(net.rates(C, p, {"T": jnp.array([293.15])}, 0)[i])
    r10 = float(net.rates(C, p, {"T": jnp.array([283.15])}, 0)[i])
    assert r10 / r20 == pytest.approx((0.3 / 0.5) ** 2, rel=1e-4)  # 0.36


# --- shared 20 degC reference constant (no bare-literal drift) ----------------


def test_t_ref_20c_value():
    from aquakin.core.temperature import T_REF_20C

    assert T_REF_20C == 293.15


def test_python_defaults_reference_the_shared_constant():
    """The standalone Python 20 degC defaults all read the single T_REF_20C
    constant, so a change to the reference cannot drift between them."""
    from aquakin.core.temperature import T_REF_20C
    from aquakin.plant.cstr import Aeration

    # aeration kLa / DO-saturation temperature-correction reference
    assert Aeration(kla=100.0).ref_T == T_REF_20C

    # A2O influent builder default operating temperature
    net = aquakin.load_model("asm2d")
    series = aquakin.plant.a2o_influent(net)
    assert float(series.T[0]) == pytest.approx(T_REF_20C)


# --- the one Celsius -> kelvin conversion -------------------------------------


@pytest.mark.parametrize(
    "T, units, expected",
    [(20.0, "celsius", 293.15), (0.0, "celsius", 273.15), (293.15, "kelvin", 293.15)],
)
def test_to_kelvin(T, units, expected):
    from aquakin.core.temperature import to_kelvin

    assert to_kelvin(T, units) == expected
    assert jnp.array_equal(to_kelvin(jnp.asarray([T, T]), units), jnp.asarray([expected] * 2))


def test_core_converts_celsius_in_one_place():
    """The speciation, precipitation and gas blocks each declare
    ``temperature_units``; they convert through ``to_kelvin`` rather than each
    writing the offset, so no other core module spells 273.15."""
    from pathlib import Path

    core = Path(aquakin.__file__).parent / "core"
    spelled = [p.name for p in sorted(core.rglob("*.py")) if "273.15" in p.read_text()]
    assert spelled == ["temperature.py"]


def test_layers_above_core_take_the_offset_from_core():
    """The plant and study layers convert between their kelvin state and the
    °C they show through ``ZERO_CELSIUS`` too, so no module outside
    ``aquakin/core`` spells 273.15."""
    from pathlib import Path

    package = Path(aquakin.__file__).parent
    spelled = [
        str(p.relative_to(package))
        for p in sorted(package.rglob("*.py"))
        if p.relative_to(package).parts[0] != "core" and "273.15" in p.read_text()
    ]
    assert spelled == []
