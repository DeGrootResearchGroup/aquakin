"""The asm3_2step_n2o_nhx model: asm3_2step_n2o with ammonia oxidation (AMO)
written as Monod in total ammonium instead of free ammonia.

Checks the one process that differs (its value against the closed form, and
that it no longer depends on pH), that every other process is the base model's,
that COD, N and charge still close, that the change is what lets the AOB keep up
at mainstream pH, and the gradient through a solve against a finite difference.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from tests.finite_difference import central_fd

_AMO = "AOB_NH3_oxidation_to_NH2OH"
_STATE = {"SO2": 2.0, "SNH4": 5.0, "SNO2": 1.0, "SNO3": 5.0, "SNH2OH": 0.5,
          "SNO": 0.001, "SS": 20.0, "XH": 500.0, "XSTO": 10.0, "XAOB": 100.0,
          "XNOB": 50.0, "SALK": 0.005}


def _rates(net, conc, pH=7.5, T=293.15):
    cond = aquakin.SpatialConditions.uniform(T=T, pH=pH)
    return np.asarray(net.rates(net.concentrations(conc), net.default_parameters(), cond.fields, 0))


def _param(net, name):
    return float(net.default_parameters()[net.param_index[name]])


def test_amo_is_monod_in_total_ammonium(asm3_2step_n2o_nhx):
    """The AMO rate is q_AOB_AMO * monod(SO2, K_O2_AOB_1) * monod(SNH4, K_NHx_AOB)
    * XAOB with K_NHx_AOB = 0.7 g N/m3, the same at pH 7.0 and 8.0."""
    net = asm3_2step_n2o_nhx
    i = net.reaction_names.index(_AMO)
    assert _param(net, "K_NHx_AOB") == 0.7
    expected = (_param(net, "q_AOB_AMO") * 2.0 / (2.0 + _param(net, "K_O2_AOB_1"))
                * 5.0 / (5.0 + 0.7) * 100.0)
    for pH in (7.0, 8.0):
        np.testing.assert_allclose(_rates(net, _STATE, pH=pH)[i], expected, rtol=1e-12)


def test_the_free_ammonia_terms_are_gone(asm3_2step_n2o_nhx):
    """The free-ammonia affinity and its expressions are removed, not left unused."""
    assert "K_NH3_AOB" not in asm3_2step_n2o_nhx.param_index
    assert "K_NHx_AOB" in asm3_2step_n2o_nhx.param_index


def test_every_other_process_is_the_base_models(asm3_2step_n2o, asm3_2step_n2o_nhx):
    """Apart from AMO, each rate equals asm3_2step_n2o's at the same state, at a
    mainstream (15 degC) and a nitritation-reactor (28 degC) temperature, and
    the stoichiometry is identical."""
    assert asm3_2step_n2o_nhx.reaction_names == asm3_2step_n2o.reaction_names
    assert asm3_2step_n2o_nhx.species == asm3_2step_n2o.species
    others = [k for k, n in enumerate(asm3_2step_n2o.reaction_names) if n != _AMO]
    for T, pH in ((288.15, 7.0), (301.05, 8.3)):
        base = _rates(asm3_2step_n2o, _STATE, pH=pH, T=T)
        nhx = _rates(asm3_2step_n2o_nhx, _STATE, pH=pH, T=T)
        assert np.count_nonzero(base[others]) > 15
        np.testing.assert_allclose(nhx[others], base[others], rtol=1e-12, atol=0.0)
    np.testing.assert_array_equal(
        np.asarray(asm3_2step_n2o_nhx.compute_stoich(asm3_2step_n2o_nhx.default_parameters())),
        np.asarray(asm3_2step_n2o.compute_stoich(asm3_2step_n2o.default_parameters())),
    )


def test_conserves_cod_nitrogen_and_charge(asm3_2step_n2o_nhx):
    assert asm3_2step_n2o_nhx.check_conservation(tol=1e-9) == []


def test_aob_keep_up_at_mainstream_ph_where_the_free_ammonia_form_does_not(
        asm3_2step_n2o, asm3_2step_n2o_nhx):
    """At 15 degC, pH 7.0, DO 2 and 2 g N/m3 ammonium, the total-ammonium AMO
    runs at its Monod value, 2/2.7 of saturation, while the free-ammonia form
    of the base model runs at under 3 % of saturation (0.27 % of the ammonium
    is free ammonia, 0.0055 g N/m3, against an affinity of 0.2 g N/m3)."""
    conc = {**_STATE, "SNH4": 2.0}
    i = asm3_2step_n2o.reaction_names.index(_AMO)
    T, pH = 288.15, 7.0
    q = _param(asm3_2step_n2o, "q_AOB_AMO") * 1.098566 ** (T - 293.15)
    full = q * 2.0 / (2.0 + 1.0) * 100.0
    nhx = _rates(asm3_2step_n2o_nhx, conc, pH=pH, T=T)[i]
    base = _rates(asm3_2step_n2o, conc, pH=pH, T=T)[i]
    np.testing.assert_allclose(nhx / full, 2.0 / 2.7, rtol=1e-10)
    pka = 6344.0 / (T * np.log(10.0))
    s_nh3 = 2.0 / (1.0 + 10.0 ** (pka - pH))
    np.testing.assert_allclose(base / full, s_nh3 / (s_nh3 + 0.2), rtol=1e-10)
    assert base / full < 0.03


def test_grad_through_solve_matches_finite_difference(asm3_2step_n2o_nhx):
    """d(summed ammonium)/d(K_NHx_AOB) through a short aerobic batch solve
    matches a central finite difference (step 1e-4 relative)."""
    net = asm3_2step_n2o_nhx
    r = aquakin.BatchReactor(net, aquakin.SpatialConditions.uniform(T=288.15, pH=7.0))
    C0 = net.concentrations({**_STATE, "SO2": 8.0, "SNH4": 10.0, "SNH2OH": 0.0, "SNO": 0.0})
    t_eval = jnp.linspace(0.0, 0.05, 4)

    def loss(p):
        return jnp.sum(r.solve(C0, params=p, t_span=(0.0, 0.05), t_eval=t_eval).C_named("SNH4"))

    p = net.default_parameters()
    i = net.param_index["K_NHx_AOB"]
    g = float(jax.grad(loss)(p)[i])
    assert g > 0.0  # a weaker affinity leaves more ammonium
    assert g == pytest.approx(central_fd(loss, p, i), rel=1e-4)
