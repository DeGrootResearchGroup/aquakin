"""The SBR aerates through the shared aeration term of the CSTR, MBR and IFAS.

Each aerated phase's kLa is the clean-water kLa of an ``Aeration`` the SBR
builds from its settings, so ``alpha``, ``beta``, the temperature correction
(``kla_theta`` and ``C_s(T)``) and co-stripped gases apply as in a CSTR. A
model without the oxygen species is refused when a phase is aerated, as a CSTR
refuses it, instead of being left unaerated (#1423, item 1).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import InterfaceSettling, SBRPhase, SBRUnit
from aquakin.plant.cstr import AerationUnit, oxygen_saturation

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
        conditions={"T": _T, "pH": 7.5}, feed="batch", **kw,
    )


def test_an_aerated_sbr_refuses_a_model_without_its_oxygen_species(asm3_2step_n2o):
    """The model calls oxygen SO2, so the default oxygen_species 'SO' is refused,
    with the CSTR's message, rather than leaving the tank unaerated."""
    with pytest.raises(ValueError, match="'sbr' aeration species 'SO' is not in the model"):
        _sbr(asm3_2step_n2o)


def test_an_unaerated_sbr_needs_no_oxygen_species(asm3_2step_n2o):
    """No phase is aerated, so the missing 'SO' is not an error and nothing is transferred."""
    sbr = _sbr(asm3_2step_n2o, phases=[SBRPhase("fill", 0.1, feed=True),
                                        SBRPhase("decant", 0.1, decant=True)])
    oxygen, stripped = sbr.oxygen_transfer(0.05, sbr.initial_state(), {}, None, None)
    assert float(jnp.max(jnp.abs(oxygen))) == 0.0
    assert float(jnp.max(jnp.abs(stripped))) == 0.0
    # Its kLa needs no time: it is zero in every phase.
    assert float(jnp.max(jnp.abs(sbr.kla_vector()))) == 0.0


def test_alpha_beta_and_stripping_act_on_the_phase_kla(asm3_2step_n2o):
    """With alpha, beta and N2O stripped at ratio 0.9, the react phase transfers
    alpha*kLa*(beta*do_sat - SO2) of oxygen and -0.9*alpha*kLa*SN2O of N2O
    (closed form); the fill phase transfers nothing."""
    sbr = _sbr(asm3_2step_n2o, oxygen_species="SO2", alpha=0.6, beta=0.95, do_sat=9.0,
               stripped={"SN2O": 0.9})
    idx = asm3_2step_n2o.species_index
    state = sbr.initial_state().at[idx["SO2"]].set(1.5).at[idx["SN2O"]].set(0.4)
    oxygen, stripped = sbr.oxygen_transfer(0.2, state, {}, None, None)
    o2, n2o = idx["SO2"], idx["SN2O"]
    assert float(oxygen[o2]) == pytest.approx(0.6 * _KLA * (0.95 * 9.0 - 1.5), rel=1e-12)
    assert float(stripped[n2o]) == pytest.approx(-0.9 * 0.6 * _KLA * 0.4, rel=1e-12)
    others = np.delete(np.asarray(oxygen + stripped), [o2, n2o])
    assert np.max(np.abs(others)) == 0.0
    fill = sbr.oxygen_transfer(0.05, state, {}, None, None)
    assert float(jnp.max(jnp.abs(fill[0]) + jnp.abs(fill[1]))) == 0.0
    # rhs adds the same transfer: it differs from an unaerated tank's by exactly it.
    unaerated = _sbr(asm3_2step_n2o, oxygen_species="SO2", phases=[
        SBRPhase("fill", 0.1, feed=True), SBRPhase("react", 0.3, mixed=True),
        SBRPhase("decant", 0.1, decant=True)])
    inlet = {"feed": _zero_stream(asm3_2step_n2o)}
    params = asm3_2step_n2o.default_parameters()
    diff = sbr.rhs(0.2, state, inlet, params) - unaerated.rhs(0.2, state, inlet, params)
    n = asm3_2step_n2o.n_species
    np.testing.assert_allclose(np.asarray(diff[:n]), np.asarray(oxygen + stripped),
                               rtol=1e-12, atol=0)


def _zero_stream(model):
    from aquakin.plant.streams import Stream

    return Stream(Q=jnp.asarray(0.0), C=jnp.zeros(model.n_species), model=model)


def test_the_temperature_correction_uses_the_static_T(asm1):
    """At the static T = 15 degC, kLa*kla_theta**(T - 20 degC) and
    do_sat*C_s(T)/C_s(20 degC), the CSTR's corrections (closed form)."""
    sbr = _sbr(asm1, temperature_correction=True, kla_theta=1.03)
    o2 = asm1.species_index["SO"]
    state = sbr.initial_state().at[o2].set(2.0)
    oxygen = sbr.oxygen_transfer(0.2, state, {}, None, None)[0]
    kla = _KLA * 1.03 ** (_T - 293.15)
    sat = 8.0 * float(oxygen_saturation(_T) / oxygen_saturation(293.15))
    assert float(oxygen[o2]) == pytest.approx(kla * (sat - 2.0), rel=1e-12)


def test_the_sbr_is_an_aeration_unit_with_alpha_and_beta_parameters(asm1):
    """The SBR is an AerationUnit; alpha and beta follow its existing parameters,
    and the transfer and its gradient follow the alpha parameter:
    d(transfer)/d(alpha) = kLa*(do_sat - SO)."""
    sbr = _sbr(asm1)
    assert isinstance(sbr, AerationUnit)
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


def test_reading_an_sbr_kla_without_the_time_is_refused(asm1):
    """The kLa follows the phases, so a reader that gives no time is refused."""
    with pytest.raises(ValueError, match="kLa follows the phase schedule"):
        _sbr(asm1).oxygen_kla()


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
    """Set corrections are written to the spec and read back; at their defaults
    they are left out, so a plant saved before they existed keeps its
    fingerprint."""
    from aquakin.plant import Plant
    from aquakin.plant.spec import spec_fingerprint

    plain = make_small_sbr_plant(phases=_aerated_phases(), oxygen_species="A")
    unit = plain.to_spec()["units"]["sbr"]
    assert not {"alpha", "beta", "temperature_correction", "kla_theta"} & set(unit)

    p = make_small_sbr_plant(phases=_aerated_phases(), oxygen_species="A", alpha=0.6,
                             beta=0.9, temperature_correction=True, kla_theta=1.03)
    spec = p.to_spec()
    unit = spec["units"]["sbr"]
    assert (unit["alpha"], unit["beta"], unit["kla_theta"]) == (0.6, 0.9, 1.03)
    assert unit["temperature_correction"] is True
    sbr = Plant.from_spec(spec).units["sbr"]
    assert (sbr.alpha, sbr.beta, sbr.kla_theta, sbr.temperature_correction) == (
        0.6, 0.9, 1.03, True)
    assert spec_fingerprint(Plant.from_spec(spec).to_spec()) == spec_fingerprint(spec)
    assert spec_fingerprint(spec) != spec_fingerprint(plain.to_spec())
