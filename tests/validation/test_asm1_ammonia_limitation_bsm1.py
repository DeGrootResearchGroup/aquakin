"""``asm1_ammonia_limitation`` on BSM1, against the shipped ``asm1``.

**This is not a validation against measured data.** No published data set
isolates a heterotroph ammonium switch (the nearest, Keskitalo et al. 2010, is a
differently structured ASM1 on a nutrient-deficient pulp-mill plant), so this
file shows only what the switch does on the benchmark plant:

- with ammonium ample against ``KNH_H`` (the switch held off by setting
  ``KNH_H`` to 1e-9 g N/m3), the variant's BSM1 steady state is ``asm1``'s in
  every state of every tank, to the steady solver's convergence;
- at the shipped ``KNH_H = 0.05`` g N/m3 the BSM1 tanks hold 1.7-8.3 g N/m3 of
  ammonium, so the switch is 0.97-0.99 and engages slightly: the aerobic
  tanks keep just enough more substrate to restore the heterotrophs' growth,
  by the closed form below, and the nitrogen states move by under 0.1 %;
- when the influent carries less nitrogen than heterotroph growth needs, the
  switch engages fully: ``asm1`` drives ammonium negative (its heterotrophs
  grow on nitrogen the tanks do not hold), while the variant holds ammonium
  just above zero and leaves the substrate it cannot use.

The plant is the open-loop BSM1 at its constant influent, with the BSM1 kinetic
parameters (Alex et al. 2008), as in ``test_bsm1_dry_weather.py``. About
3 minutes (five steady states).

References
----------
Alex, J. et al. (2008). Benchmark Simulation Model no. 1 (BSM1). Lund
University report LTH-IEA-7229.
"""

import numpy as np
import pytest

import aquakin
from aquakin.plant.bsm import build_bsm1
from aquakin.plant.bsm.bsm1 import BSM1_Q_AVG
from aquakin.plant.bsm.bsm2 import BSM2_ASM1_PARAMETERS

pytestmark = pytest.mark.validation

#: The BSM1 constant (stabilization) influent, Alex et al. (2008) Table 5.
_CONSTANT = {
    "SI": 30.0,
    "SS": 69.5,
    "XI": 51.2,
    "XS": 202.32,
    "XB_H": 28.17,
    "SNH": 31.56,
    "SND": 6.95,
    "XND": 10.59,
    "SALK": 7.0,
}
#: The same influent with 4 g N/m3 of ammonium and no organic nitrogen: less
#: nitrogen than the heterotrophs' growth on its COD needs.
_LOW_NITROGEN = {**_CONSTANT, "SNH": 4.0, "SND": 0.0, "XND": 0.0}
_TANKS = ("tank1", "tank2", "tank3", "tank4", "tank5")
_AEROBIC = ("tank3", "tank4", "tank5")
_VARIANT = "asm1_ammonia_limitation"
_KNH_H = 0.05  # g N/m3, the shipped half-saturation


def _steady_states(name, influent, **overrides):
    """The open-loop BSM1 steady state of model ``name`` fed ``influent``,
    with the BSM1 kinetic parameters (and ``overrides``) at the model's
    reference temperature: ``{tank: {species: value}}``."""
    model = aquakin.load_model(name)
    plant = build_bsm1(model, settler_interface_flux="takacs")
    plant.add_influent("feed", model.influent(influent, Q=BSM1_Q_AVG), to=plant.influent_endpoint)
    values = {**BSM2_ASM1_PARAMETERS, **overrides}
    steady = plant.steady_state(plant.parameter_values({f"{name}.{k}": v for k, v in values.items()}))
    assert bool(steady.converged)
    states = plant.states_by_unit(steady.state)
    index = model.species_index
    return {tank: {s: float(states[tank][i]) for s, i in index.items()} for tank in _TANKS}


@pytest.fixture(scope="module")
def bsm1():
    """``asm1`` and the variant at their BSM1 steady states."""
    return {
        "asm1": _steady_states("asm1", _CONSTANT),
        "variant": _steady_states(_VARIANT, _CONSTANT),
        "switch_off": _steady_states(_VARIANT, _CONSTANT, KNH_H=1e-9),
        "asm1_low_n": _steady_states("asm1", _LOW_NITROGEN),
        "variant_low_n": _steady_states(_VARIANT, _LOW_NITROGEN),
    }


@pytest.mark.verifies(
    "asm1_ammonia_limitation",
    source="asm1 on BSM1, with ammonium ample",
    against="another_model",
    scope="partial: only where ammonium is ample; the switch itself has no published form",
)
def test_with_ample_ammonium_the_variant_reproduces_asm1_on_bsm1(bsm1):
    """With ``KNH_H`` at 1e-9 g N/m3 (ammonium in every tank more than 1e9
    times it, so the switch is 1 to round-off) every state in every tank equals
    ``asm1``'s to 1e-5: each steady state is converged to a scaled residual of
    1e-9, and the two differ by up to 2e-7."""
    misses = [
        (tank, s, value, bsm1["asm1"][tank][s])
        for tank in _TANKS
        for s, value in bsm1["switch_off"][tank].items()
        if value != pytest.approx(bsm1["asm1"][tank][s], rel=1e-5, abs=1e-9)
    ]
    assert misses == []


def test_at_the_shipped_knh_bsm1_substrate_rises_by_the_switch_closed_form(bsm1):
    """At the shipped ``KNH_H`` the switch ``f = SNH / (KNH_H + SNH)`` is
    0.97-0.99 in the aerobic tanks. Holding the heterotrophs' growth needs
    ``SS / (KS + SS)`` larger by ``1 / f``, so ``ln SS`` rises by
    ``-ln f * (KS + SS) / KS`` (KS = 10 g COD/m3). The modelled rise matches
    it to 5 %: the closed form ignores the small changes in oxygen and in the
    substrate fed from the tank upstream (it is 1.6 % off in tanks 4 and 5).
    The nitrogen states and the heterotrophs move by under 0.1 %."""
    for tank in _AEROBIC:
        base, variant = bsm1["asm1"][tank], bsm1["variant"][tank]
        f = base["SNH"] / (_KNH_H + base["SNH"])
        assert 0.97 < f < 0.995, tank
        expected = -np.log(f) * (10.0 + base["SS"]) / 10.0
        assert np.log(variant["SS"] / base["SS"]) == pytest.approx(expected, rel=0.05), tank
        for s in ("SNH", "SNO", "XB_H", "XB_A"):
            assert variant[s] == pytest.approx(base[s], rel=1e-3), (tank, s)


def test_when_nitrogen_runs_out_the_switch_stops_heterotroph_growth(bsm1):
    """On the low-nitrogen influent ``asm1``'s heterotrophs grow on ammonium
    the tanks do not hold: its ammonium goes below -4 g N/m3 in the aerobic
    tanks. The variant's ammonium stays non-negative and below ``KNH_H`` (its
    switch is under 0.5 there), and the substrate its heterotrophs cannot use
    leaves the last tank: more than 50 g COD/m3 against ``asm1``'s 1.3."""
    for tank in _AEROBIC:
        assert bsm1["asm1_low_n"][tank]["SNH"] < -4.0, tank
        assert 0.0 <= bsm1["variant_low_n"][tank]["SNH"] < _KNH_H, tank
    assert bsm1["asm1_low_n"]["tank5"]["SS"] < 2.0
    assert bsm1["variant_low_n"]["tank5"]["SS"] > 50.0
