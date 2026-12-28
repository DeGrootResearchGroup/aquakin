"""A recycle's ``initial_value`` may be given in the model of either end (#2103)."""

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import (
    ADM1DigesterUnit,
    CSTRUnit,
    IdealThickener,
    MixerUnit,
    Plant,
    RatioSplitter,
)
from aquakin.plant.interfaces import ADM1toASM1, ASM1toADM1
from aquakin.plant.streams import Stream

FEED = {"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17, "XB_A": 1.0,
        "SNH": 31.56, "SND": 6.0, "XND": 10.0, "SALK": 7.0}  # fmt: skip


def _plant(asm1, adm1, seed_model):
    """A return sludge that stays in ASM1, and a digester's reject that crosses
    from ADM1, seeded in ``seed_model`` (``None``: not seeded)."""
    plant = Plant("two_recycles", time_unit="d")
    plant.add_unit(MixerUnit("mix", model=asm1, input_port_names=["feed", "reject", "ras"]))
    plant.add_unit(CSTRUnit("tank", asm1, 300.0, ["in"], conditions={"T": 288.15}))
    plant.add_unit(RatioSplitter("split", asm1, {"ras": 0.5, "on": 0.5}))
    plant.add_unit(IdealThickener("thickener", asm1, target_tss_percent=3.0))
    plant.add_unit(ADM1DigesterUnit("digester", adm1, volume=200.0))
    plant.add_influent("feed", asm1.influent(FEED, Q=1000.0, T=288.15), to="mix.feed")
    plant.connect("mix", "tank")
    plant.connect("tank", "split")
    plant.connect("split.on", "thickener")
    plant.connect("split.ras", "mix.ras")
    plant.connect("thickener.underflow", "digester", translator=ASM1toADM1(asm1, adm1))
    seed = seed_model and Stream(
        Q=jnp.asarray(5.0), C=seed_model.default_concentrations(), model=seed_model,
        scalars={"T": jnp.asarray(288.15)},
    )  # fmt: skip
    plant.connect(
        "digester", "mix.reject", translator=ADM1toASM1(adm1, asm1), initial_value=seed or None
    )
    return plant


@pytest.fixture(scope="module")
def unseeded(asm1, adm1):
    return _solved(_plant(asm1, adm1, None))


def _solved(plant):
    return np.asarray(plant.solve(t_span=(0.0, 1.0), t_eval=jnp.array([1.0])).state[-1])


@pytest.mark.parametrize("end", ["source", "destination"])
def test_a_seed_in_either_end_s_model_gives_the_unseeded_answer(asm1, adm1, unseeded, end):
    """In the destination's, the solve stopped with ``All input arrays must have
    the same shape``: the two recycles were stacked as if both held 13 species."""
    plant = _plant(asm1, adm1, adm1 if end == "source" else asm1)
    np.testing.assert_allclose(_solved(plant), unseeded, rtol=1e-6, atol=1e-9)


def test_a_seed_in_a_flowsheet_file_solves(asm1, adm1, unseeded):
    """A file's seed is always in the destination unit's model."""
    plant = Plant.from_spec(_plant(asm1, adm1, asm1).to_spec())
    np.testing.assert_allclose(_solved(plant), unseeded, rtol=1e-6, atol=1e-9)
