"""The BSM2 ASM1 parameter vector: the benchmark's 15 °C values over the defaults."""

import numpy as np

from aquakin.plant.bsm.bsm2 import bsm2_asm1_parameter_vector

# The BSM2 ASM1 kinetic and stoichiometric set at 15 °C, typed from the BSM2
# benchmark definition (Gernaey et al., Benchmarking of Control Strategies for
# Wastewater Treatment Plants, IWA STR No. 23, 2014), not read from the module.
_BSM2_15C = {
    "muH": 4.0,
    "KS": 10.0,
    "KOH": 0.2,
    "KNO": 0.5,
    "etag": 0.8,
    "muA": 0.5,
    "KNH_A": 1.0,
    "KOA": 0.4,
    "bH": 0.3,
    "bA": 0.05,
    "ka": 0.05,
    "kh": 3.0,
    "KX": 0.1,
    "etah": 0.8,
    "Y_H": 0.67,
    "Y_A": 0.24,
    "i_XB": 0.08,
    "i_XP": 0.06,
    "f_P": 0.08,
}


def test_asm1_vector_carries_every_bsm2_value(asm1):
    """Every ASM1 parameter takes its BSM2 value, by name, in model order."""
    p = np.asarray(bsm2_asm1_parameter_vector(asm1))
    assert sorted(asm1.parameters) == sorted(_BSM2_15C)
    expected = [_BSM2_15C[name] for name in asm1.parameters]
    np.testing.assert_array_equal(p, expected)
    # The overrides are real: the 20 °C defaults differ for the rates.
    assert not np.array_equal(np.asarray(asm1.default_parameters()), p)


def test_a_model_without_the_asm1_names_keeps_its_defaults(simple_model):
    """Names the model does not declare are skipped, leaving its defaults."""
    np.testing.assert_array_equal(
        np.asarray(bsm2_asm1_parameter_vector(simple_model)),
        np.asarray(simple_model.default_parameters()),
    )
