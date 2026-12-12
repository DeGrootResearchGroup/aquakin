"""``bsm1_parameters``: the BSM1 benchmark's ASM1 parameter set on a BSM1 plant.

The shipped ``asm1`` defaults are the textbook 20 °C set; the benchmark defines
BSM1 with its own (Alex et al. 2008), and only with it does the plant reach the
published open-loop steady state.
"""

import numpy as np
import pytest

import aquakin
from aquakin.plant import Aeration
from aquakin.plant.bsm import bsm1_parameters, build_bsm1

# The BSM1 ASM1 parameters that differ from the textbook defaults (Alex et al.
# 2008, Table 2.2), as the report prints them.
_PUBLISHED = {
    "muH": 4.0, "KS": 10.0, "bH": 0.3, "muA": 0.5,
    "ka": 0.05, "KX": 0.1, "etah": 0.8, "i_XB": 0.08,
}

# The open-loop steady state under the constant influent (Alex et al. 2008,
# Table 3.1), to the digits the report prints.
_STEADY = {
    ("tank5", "SO"): 0.49094,
    ("tank5", "SNO"): 10.415,
    ("tank5", "SNH"): 1.7333,
    ("tank1", "XB_H"): 2551.8,
}

_FEED = {"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,
         "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}


@pytest.fixture(scope="module")
def bsm1(asm1):
    plant = build_bsm1(asm1, settler_interface_flux="takacs")
    plant.add_influent("feed", asm1.influent(_FEED, Q=18446.0))
    return plant


def test_bsm1_parameters_set_the_published_kinetics_and_nothing_else(bsm1):
    params = np.asarray(bsm1_parameters(bsm1))
    defaults = np.asarray(bsm1.parameter_values())
    for name, value in _PUBLISHED.items():
        assert params[bsm1.parameter_index(f"asm1.{name}")] == value
    changed = {bsm1.parameter_names()[i] for i in np.flatnonzero(params != defaults)}
    assert {f"asm1.{n}" for n in _PUBLISHED} <= changed
    assert all(name.startswith("asm1.") for name in changed)  # no flow or kLa moved


def test_bsm1_parameters_reach_the_published_open_loop_steady_state(bsm1):
    ss = bsm1.steady_state(params=bsm1_parameters(bsm1))
    assert bool(ss.converged)
    named = bsm1.named_state(ss.state)
    for (tank, species), published in _STEADY.items():
        # rel 1e-4: the report prints five significant figures.
        assert named[tank][species] == pytest.approx(published, rel=1e-4), (tank, species)


def test_bsm1_parameters_refuse_a_model_without_the_asm1_names():
    asm3 = aquakin.load_model("asm3")  # names its oxygen SO2 and its kinetics its own way
    aeration = {f"tank{i}": Aeration(kla=240.0, species="SO2") for i in (3, 4, 5)}
    plant = build_bsm1(asm3, use_takacs=False, aeration=aeration)
    with pytest.raises(ValueError, match=r"needs an ASM1-named model.*'asm3' lacks 'KOH', 'KNO', 'etag'"):
        bsm1_parameters(plant)
