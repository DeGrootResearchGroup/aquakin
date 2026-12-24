"""The plant-wide core model's digester on BSM2's digester feed.

The feed is the BSM2 open-loop steady state's digester feed, the
activated-sludge (ASM1) sludge mix of primary and thickened secondary sludge;
the core model, whose species are the activated-sludge ones, takes it
directly, and the digester has BSM2's dimensions and temperature.

Checked, each independently of any fitted value:

- the feed is BSM2's: put through the interface, it reproduces the published
  ADM1 digester input;
- the digester's COD balance closes at steady state: what the sludge brings
  equals what leaves in the digestate and as methane;
- digestion does not depend on which organisms carry the feed's COD: with the
  feed's heterotrophs moved into slowly biodegradable organics (same COD), the
  digester makes no less methane. (Hydrolysis catalyzed by the heterotrophs
  alone made 113 against 1067 kg CH4/d here.)

Not asserted, for the record: on this feed the core makes 1162 kg CH4/d
against ADM1's 1065 (+9.1%) and destroys 58.7% of the particulate COD against
54.2%. Both are model results; the core's hydrolysis constants are ASM2d's
and Siegrist et al.'s (2002), not fitted to ADM1. Its ammonium is 2065
against ADM1's 1323 g N/m3, but the feed already accounts for 745 of the
difference: the core's inerts and biomass carry less N than ASM1's (0.02 and
0.07 g N/g COD against 0.06 and 0.08), so the translated feed holds 773 g N/m3
of ammonium where ADM1's holds 28. Acetate is 142 against 89 g COD/m3, but
the core lumps butyrate and valerate into acetate and propionate: total VFA
is 160 against 133.

About 30 s.
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax.numpy as jnp
import pytest

import aquakin
from aquakin.plant import Plant
from aquakin.plant.headspace import HeadspaceDigesterUnit
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.interfaces import ASM1toADM1
from tests.validation.bsm2_digester_reference import INFLUENT, T_OP, V_LIQ

sys.path.insert(0, str(Path(__file__).parents[2] / "examples" / "plantwide" / "bsm1"))

pytestmark = pytest.mark.validation

CORE = Path(__file__).parents[2] / "examples" / "plantwide" / "models" / "plantwide_core.yaml"

# The digester feed (ASM1, g/m3; SALK mol/m3) of aquakin's BSM2 at its
# constant-influent open-loop steady state (``build_bsm2`` with
# ``bsm2_parameters``, solved by ``plant.steady_state`` from
# ``bsm2_warm_start``): the ``sludge_mix`` output.
Q_FEED = 178.3695
ASM1_FEED = {
    "SI": 28.0656, "SS": 48.9797, "XI": 10366.0329, "XS": 20385.7953,
    "XB_H": 10158.5609, "XB_A": 549.8798, "XP": 3218.0546, "SO": 0.2507,
    "SNO": 1.6704, "SNH": 28.9021, "SND": 4.6861, "XND": 906.5724, "SALK": 7.1548,
}  # fmt: skip
# BSM2's digester pH at its steady state; pH is a condition of the core model.
PH = 7.26
def test_feed_translates_to_the_published_bsm2_digester_input():
    """Through BSM2's interface the feed is the published ADM1 input, to 0.3%
    on every organic and nitrogen state (the inorganic carbon depends on the
    interface's charge balance and is not compared). The interface reads BSM2's
    ASM1 parameters, whose biomass nitrogen content (0.08) is not the ASM1
    default."""
    from aquakin.plant.bsm.bsm2 import bsm2_asm1_parameter_vector

    asm1, adm1 = aquakin.load_model("asm1"), aquakin.load_model("adm1")
    C = jnp.array([ASM1_FEED[s] for s in asm1.species])
    out = ASM1toADM1(source_model=asm1, target_model=adm1).translate_with_parameters(
        C, bsm2_asm1_parameter_vector(asm1), None
    )
    for name, ref in INFLUENT.items():
        if name == "S_IC":
            continue
        assert float(out[adm1.species_index[name]]) == pytest.approx(ref, rel=3e-3), name


def _core_feed(core):
    """The ASM1 feed in the core model's species, as the BSM1 comparison
    carries ASM1 over (``bsm1_comparison.carry_over``): inert particulates and
    endogenous products are both ``XI``, alkalinity is inorganic carbon, and
    total N is kept by putting the difference between the two models' organic
    N contents in ammonium."""
    import bsm1_comparison

    return bsm1_comparison.carry_over(core, ASM1_FEED)


def _digest(core, feed):
    """The core digester on ``feed``, after 900 days, saved daily over the last
    10 (steady: no state changes by more than the solve's rtol, 1e-6, over
    the last 100 days)."""

    def vector(values):
        return jnp.array([values.get(s, 0.0) for s in core.species])

    plant = Plant("digester", time_unit="d")
    plant.add_unit(
        HeadspaceDigesterUnit(
            name="digester",
            model=core,
            volume=V_LIQ,
            gas_volume=300.0,
            conditions={"T": T_OP, "pH": PH},
        )
    )
    C_in = vector(feed)
    plant.add_influent(
        "sludge",
        InfluentSeries(
            t=jnp.asarray([0.0, 1000.0]),
            Q=jnp.asarray([Q_FEED, Q_FEED]),
            C=jnp.stack([C_in, C_in]),
            model=core,
        ),
        to="digester.inlet",
    )
    seed = {**feed, "XPRO": 100.0, "XAC": 500.0, "XH2M": 200.0}
    y0 = plant.initial_state(
        overrides={"digester": jnp.concatenate([vector(seed), jnp.zeros(len(core.gases.entries))])}
    )
    sol = plant.solve(t_span=(0.0, 900.0), t_eval=jnp.linspace(890.0, 900.0, 11), y0=y0)
    return plant, sol


@pytest.fixture(scope="module")
def core_digester():
    core = aquakin.load_model_from_file(CORE)
    feed = _core_feed(core)
    plant, sol = _digest(core, feed)
    return core, feed, plant, sol


def test_digester_cod_balance_closes(core_digester):
    """Inflow = digestate outflow + methane + accumulation, to 1e-4 of the
    inflow: the solve's rtol is 1e-6, and the fluxes are integrated by the
    trapezoid rule over 11 saved days on an almost constant state."""
    _, _, plant, sol = core_digester
    cod = plant.mass_balance(sol, components=("COD",))["COD"]
    assert cod.gas > 0.0
    assert abs(cod.imbalance) < 1e-4 * cod.inflow


def test_digestion_does_not_depend_on_which_organisms_carry_the_feed(core_digester):
    """The feed's heterotrophs (all but 1000 g COD/m3) moved into slowly
    biodegradable organics, same COD: the digester makes at least as much
    methane. Decaying heterotrophs leave a fraction as inerts, so the moved COD
    is if anything more degradable."""
    core, feed, plant, sol = core_digester
    shifted = dict(feed, XH=1000.0, XS=feed["XS"] + feed["XH"] - 1000.0)
    plant_low, sol_low = _digest(core, shifted)
    assert float(plant_low.digester_gas(sol_low).ch4[-1]) >= float(plant.digester_gas(sol).ch4[-1])
