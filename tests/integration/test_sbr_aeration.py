"""The SBR aerates through the shared aeration term of the CSTR, MBR and IFAS.

Each aerated phase's kLa is the clean-water kLa of the ``Aeration`` the SBR
builds from its settings, so the corrections of its ``SBRAeration`` (``alpha``,
``beta``, the temperature correction's ``kla_theta`` and ``C_s(T)``) and
co-stripped gases apply as they do in a CSTR. A model without the oxygen
species is refused when a phase is aerated, as a CSTR refuses it, instead of
being left unaerated (#1423, item 1).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import InterfaceSettling, Plant, SBRAeration, SBRPhase, SBRUnit
from aquakin.plant.cstr import oxygen_saturation
from aquakin.plant.spec import SpecError, spec_fingerprint
from aquakin.plant.streams import Stream

_KLA = 240.0
_T = 288.15


def _phases():
    # react, the only aerated phase, runs over (0.1, 0.4) of each 0.5 d cycle.
    return [
        SBRPhase("fill", 0.1, feed=True),
        SBRPhase("react", 0.3, kla=_KLA),
        SBRPhase("decant", 0.1, decant=True),
    ]


def _sbr(model, phases=None, **kw):
    return SBRUnit(
        "sbr", model, phases or _phases(), full_volume=1000.0, feed_flow=5000.0,
        decant_flow=5000.0, settling=InterfaceSettling(v_settle=400.0, area=200.0),
        conditions={k: v for k, v in {"T": _T, "pH": 7.5}.items()
                    if k in model.conditions_required},
        feed="batch", **kw,
    )


def test_an_aerated_sbr_refuses_a_model_without_its_oxygen_species(asm3_2step_n2o):
    """The model calls oxygen SO2, so the default oxygen_species 'SO' is refused,
    with the CSTR's message, rather than leaving the tank unaerated."""
    with pytest.raises(ValueError, match="'sbr' aeration species 'SO' is not in the model"):
        _sbr(asm3_2step_n2o)


def test_following_the_refusal_with_the_model_oxygen_aerates(asm3_2step_n2o):
    """Naming the model's oxygen, as the refusal implies, aerates the react phase
    at kLa*(do_sat - SO2) (closed form)."""
    sbr = _sbr(asm3_2step_n2o, oxygen_species="SO2")
    o2 = asm3_2step_n2o.species_index["SO2"]
    state = sbr.initial_state().at[o2].set(1.5)
    oxygen = sbr.oxygen_transfer(0.2, state, {}, None, None)[0]
    assert float(oxygen[o2]) == pytest.approx(_KLA * (8.0 - 1.5), rel=1e-12)


def test_an_unaerated_sbr_needs_no_oxygen_species(asm3_2step_n2o):
    """No phase is aerated, so the missing 'SO' is not an error and nothing is transferred."""
    sbr = _sbr(asm3_2step_n2o, phases=[SBRPhase("fill", 0.1, feed=True),
                                        SBRPhase("decant", 0.1, decant=True)])
    oxygen, stripped = sbr.oxygen_transfer(0.05, sbr.initial_state(), {}, None, None)
    assert float(jnp.max(jnp.abs(oxygen))) == 0.0
    assert float(jnp.max(jnp.abs(stripped))) == 0.0


def test_alpha_beta_and_stripping_act_on_the_phase_kla(asm3_2step_n2o):
    """With alpha, beta and N2O stripped at ratio 0.9, the react phase transfers
    alpha*kLa*(beta*do_sat - SO2) of oxygen and -0.9*alpha*kLa*SN2O of N2O
    (closed form), and rhs adds exactly that; the fill phase transfers nothing."""
    aeration = SBRAeration(alpha=0.6, beta=0.95, stripped={"SN2O": 0.9})
    sbr = _sbr(asm3_2step_n2o, oxygen_species="SO2", do_sat=9.0, aeration=aeration)
    idx = asm3_2step_n2o.species_index
    o2, n2o = idx["SO2"], idx["SN2O"]
    state = sbr.initial_state().at[o2].set(1.5).at[n2o].set(0.4)
    oxygen, stripped = sbr.oxygen_transfer(0.2, state, {}, None, None)
    assert float(oxygen[o2]) == pytest.approx(0.6 * _KLA * (0.95 * 9.0 - 1.5), rel=1e-12)
    assert float(stripped[n2o]) == pytest.approx(-0.9 * 0.6 * _KLA * 0.4, rel=1e-12)
    assert float(oxygen[n2o]) == 0.0 and float(stripped[o2]) == 0.0
    others = np.delete(np.asarray(oxygen + stripped), [o2, n2o])
    assert np.max(np.abs(others)) == 0.0
    fill = sbr.oxygen_transfer(0.05, state, {}, None, None)
    assert float(jnp.max(jnp.abs(fill[0]) + jnp.abs(fill[1]))) == 0.0

    # rhs adds the same transfer: it differs from an unaerated tank's by exactly it.
    unaerated = _sbr(asm3_2step_n2o, oxygen_species="SO2", phases=[
        SBRPhase("fill", 0.1, feed=True), SBRPhase("react", 0.3, mixed=True),
        SBRPhase("decant", 0.1, decant=True)])
    model = asm3_2step_n2o
    inlet = {"feed": Stream(Q=jnp.asarray(0.0), C=jnp.zeros(model.n_species), model=model)}
    params = model.default_parameters()
    diff = sbr.rhs(0.2, state, inlet, params) - unaerated.rhs(0.2, state, inlet, params)
    np.testing.assert_allclose(np.asarray(diff[:model.n_species]),
                               np.asarray(oxygen + stripped), rtol=1e-12, atol=0)


def test_the_temperature_correction_uses_the_static_T(asm1):
    """At the static T = 15 degC: kLa*kla_theta**(T - 20 degC) and
    do_sat*C_s(T)/C_s(20 degC), the CSTR's corrections (closed form)."""
    sbr = _sbr(asm1, aeration=SBRAeration(temperature_correction=True, kla_theta=1.03))
    o2 = asm1.species_index["SO"]
    state = sbr.initial_state().at[o2].set(2.0)
    oxygen = sbr.oxygen_transfer(0.2, state, {}, None, None)[0]
    kla = _KLA * 1.03 ** (_T - 293.15)
    sat = 8.0 * float(oxygen_saturation(_T) / oxygen_saturation(293.15))
    assert float(oxygen[o2]) == pytest.approx(kla * (sat - 2.0), rel=1e-12)


def test_alpha_and_beta_are_parameters_after_the_existing_ones(asm1):
    """alpha and beta follow the SBR's existing parameters, and the transfer and
    its gradient follow the alpha parameter: d(transfer)/d(alpha) = kLa*(do_sat - SO)."""
    sbr = _sbr(asm1)
    names = list(sbr._setpoint_values())
    assert names == ["decant_flow", "do_sat", "T", "react.kla", "alpha", "beta"]
    o2 = asm1.species_index["SO"]
    state = sbr.initial_state().at[o2].set(2.0)
    base = jnp.concatenate([asm1.default_parameters(),
                            jnp.asarray(sbr.flow_param_defaults(), dtype=float)])
    slot = asm1.n_params + names.index("alpha")

    def transfer(alpha):
        return sbr.oxygen_transfer(0.2, state, {}, base.at[slot].set(alpha), None)[0][o2]

    assert float(transfer(0.5)) == pytest.approx(0.5 * _KLA * (8.0 - 2.0), rel=1e-12)
    assert float(jax.grad(transfer)(0.5)) == pytest.approx(_KLA * (8.0 - 2.0), rel=1e-12)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"alpha": -0.1}, "SBRAeration alpha must be >= 0"),
        ({"kla_theta": 0.0}, "SBRAeration kla_theta must be > 0"),
        ({"saturation_model": "nope"}, "Unknown saturation_model 'nope'"),
    ],
)
def test_sbr_aeration_refuses_corrections_out_of_range(settings, message):
    """The corrections are checked as an Aeration's are, by the same function."""
    with pytest.raises(ValueError, match=message):
        SBRAeration(**settings)


def _aerated_phases():
    # The small SBR's cycle, aerated in its react phase.
    return [
        SBRPhase("fill", 5.0, feed=True),
        SBRPhase("react", 10.0, kla=2.0),
        SBRPhase("settle", 5.0, settle=True),
        SBRPhase("decant", 5.0, decant=True),
        SBRPhase("idle", 2.0),
    ]


def test_the_aeration_corrections_round_trip_through_the_spec(make_small_sbr_plant):
    """Set corrections are written to the spec as a ``phases`` aeration and read
    back; unset, the setting is left out, so a plant saved before it existed
    keeps its fingerprint."""
    plain = make_small_sbr_plant(phases=_aerated_phases(), oxygen_species="A")
    assert "aeration" not in plain.to_spec()["units"]["sbr"]

    aeration = SBRAeration(alpha=0.6, beta=0.9, temperature_correction=True, kla_theta=1.03)
    p = make_small_sbr_plant(phases=_aerated_phases(), oxygen_species="A", aeration=aeration)
    spec = p.to_spec()
    written = spec["units"]["sbr"]["aeration"]
    assert written["kind"] == "phases"
    assert (written["alpha"], written["beta"], written["kla_theta"]) == (0.6, 0.9, 1.03)
    assert written["temperature_correction"] is True
    back = Plant.from_spec(spec)
    assert back.units["sbr"].aeration == aeration
    assert spec_fingerprint(back.to_spec()) == spec_fingerprint(spec)
    assert spec_fingerprint(spec) != spec_fingerprint(plain.to_spec())


def test_stripped_gases_cannot_be_saved_to_a_spec(make_small_sbr_plant, tmp_path):
    """``stripped`` is set from Python only: saving it is refused, naming the
    setting, and writes nothing."""
    p = make_small_sbr_plant(phases=_aerated_phases(), oxygen_species="A",
                             aeration=SBRAeration(stripped={"B": 1.0}))
    with pytest.raises(SpecError, match="'aeration' setting 'stripped' has the wrong type"):
        p.to_spec(tmp_path / "plant.yaml")
    assert list(tmp_path.iterdir()) == []
