"""BSM2 on the plant-wide core and as shipped, at the constant influent's steady
state (``examples/plantwide/bsm2``).

A comparison of two models, not a validation: what is asserted is that each plant
is solved and accounted for, never that the two agree. The differences are in the
example's README. About 5 minutes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "examples" / "plantwide" / "bsm2"))
import bsm2_comparison
import bsm2_figures

# g O2 of electrons one g of nitrate N accepts from ammonium up.
NITRATE_COD = 64.0 / 14.0


def _solved(case):
    plant, params, y, solve = bsm2_comparison.steady(case)
    figures = bsm2_figures.figures(plant, bsm2_comparison.at_rest(plant, params, y), params)
    return solve, np.asarray(y), figures


@pytest.fixture(scope="module")
def one_model():
    return _solved("B")


@pytest.fixture(scope="module")
def two_models():
    return _solved("A")


@pytest.mark.slow
def test_bsm2_on_the_core_settles_and_closes_its_balances(one_model):
    """A stable steady state, no population or substrate below zero, and COD and N
    in equal to out, to 1e-6 of the inflow, with nothing changed on the way to or
    from the digester."""
    solve, y, figures = one_model
    assert solve["converged"]
    assert solve["method"] == "ptc"
    assert y.min() >= 0.0
    for q in ("COD", "N"):
        assert abs(figures["balances"][q]["open"]) < 1e-6
    for crossing in figures["interfaces"].values():
        assert crossing["COD"]["lost"] == crossing["N"]["lost"] == 0.0
        assert set(crossing["relabelled"].values()) == {0.0}


@pytest.mark.slow
def test_bsm2_on_the_core_nitrifies_denitrifies_and_digests(one_model):
    """Every group the core needs for BSM2 persists where it works, and ammonium
    falls and nitrate rises along the aerated tanks."""
    _, _, figures = one_model
    tanks = figures["tanks"]
    assert tanks["tank5"]["NH4"] < 0.1 * tanks["tank2"]["NH4"]
    assert tanks["tank5"]["NO3"] > tanks["tank2"]["NO3"] + 5.0
    assert tanks["tank2"]["NO3"] < tanks["tank1"]["NO3"]
    # More than half of the digested COD leaves as methane at 4 g COD/g.
    digester = figures["digester"]
    destroyed = digester["solids COD fed"] * digester["solids COD destroyed %"] / 100.0
    assert 0.5 * destroyed < 4.0 * digester["methane"] < destroyed + 100.0


@pytest.mark.slow
def test_what_the_shipped_bsm2_does_not_close_is_what_its_interfaces_drop(two_models):
    """The plant with ASM1 and ADM1 is open by 8e-4 of its COD and 3e-4 of its N.
    That is its interfaces' losses, to 1e-6 of the inflow: nitrogen made from
    nitrate on the way in, dissolved methane and hydrogen on the way out. (The
    plant balance does not count nitrate's electrons; ``crossing`` does.)"""
    solve, _, figures = two_models
    assert solve["converged"]
    lost = {
        q: sum(crossing[q]["lost"] for crossing in figures["interfaces"].values())
        for q in ("COD", "N")
    }
    cod, n = figures["balances"]["COD"], figures["balances"]["N"]
    assert n["open"] > 1e-4
    assert n["open"] * n["inflow"] == pytest.approx(lost["N"], abs=1e-6 * n["inflow"])
    expected = lost["COD"] + NITRATE_COD * lost["N"]
    assert cod["open"] > 5e-4
    assert cod["open"] * cod["inflow"] == pytest.approx(expected, abs=1e-6 * cod["inflow"])
