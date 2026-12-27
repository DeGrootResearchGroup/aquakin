"""The derivative of the ASM1-to-ADM1 interface by a species that is absent (#2076)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant.interfaces import ASM1toADM1


@pytest.fixture(scope="module")
def nets():
    return aquakin.load_model("asm1"), aquakin.load_model("adm1")


@pytest.mark.parametrize("absent", [
    ("SO", "SNO", "XB_A"),
    ("SO", "SNO", "SS"),
    ("SI", "SND", "XND", "SNH"),
    ("SO", "SNO", "XB_H", "XB_A", "XS", "XND"),
], ids=["no nitrifiers", "no substrate", "no nitrogen or inerts", "solubles only"])
def test_the_derivative_by_an_absent_species_is_the_one_from_above(nets, absent):
    """Where a demand and the pool it draws on are both 0, more of either draws
    nothing. Each column of the Jacobian by a species at 0 is the one-sided
    difference of the map, which is linear between its kinks (#2076)."""
    asm1, adm1 = nets
    trans = ASM1toADM1(asm1, adm1)
    index = [asm1.species_index[name] for name in absent]
    C = jnp.maximum(asm1.default_concentrations(), 1.0).at[jnp.array(index)].set(0.0)

    def mapped(c):
        return trans.translate(c, digester_pH=7.0)

    jacobian = np.asarray(jax.jacfwd(mapped)(C))
    for name, i in zip(absent, index, strict=True):
        slope = np.asarray((mapped(C.at[i].set(1e-3)) - mapped(C)) / 1e-3)
        np.testing.assert_allclose(jacobian[:, i], slope, rtol=0, atol=1e-9, err_msg=name)
