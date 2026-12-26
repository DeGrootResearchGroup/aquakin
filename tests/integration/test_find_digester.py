"""Which unit of a plant is its digester: the one that runs ADM1's reactions,
not one that only carries or stores an ADM1 stream, wherever each is listed.

The solutions hold one state over time (the digester at BSM2's published one),
so every figure is that state's value.
"""

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.core.methanogens import MethanogensNotGrowingWarning
from aquakin.plant import CSTRUnit, IdealThickener, InfluentSeries, MixerUnit, Plant, RatioSplitter
from aquakin.plant.biogas import digester_gas, digester_unit_name, is_digester
from aquakin.plant.digester import ADM1DigesterUnit
from aquakin.plant.performance import evaluate_plant
from aquakin.plant.results import PlantSolution
from aquakin.plant.state_checks import check_returned_state
from aquakin.plant.storage import StorageTank
from tests.validation.bsm2_digester_reference import INFLUENT, Q_FEED, REFERENCE_SS, T_OP, V_LIQ


def _particulates(adm1):
    return tuple(s for s in adm1.species if s.startswith("X_"))


#: A unit with ADM1's streams that is no digester: name -> (maker, whether it is fed the digester's effluent).
CARRIERS = {
    "mixer": (lambda m: MixerUnit("x", ["in"], m), False),
    "splitter": (lambda m: RatioSplitter("x", m, {"out": 0.999, "waste": 0.001}), False),
    "storage tank": (lambda m: StorageTank("x", m, 100.0, output_flow=Q_FEED), False),
    "dewatering": (
        lambda m: IdealThickener(
            "x", m, 28.0, settling_species=_particulates(m), tss_species=_particulates(m), input_port="in"
        ),
        True,
    ),
}


def _digester(adm1, name="dig", volume=V_LIQ):
    return ADM1DigesterUnit(name, adm1, volume, conditions={"T": T_OP})


def _plant(adm1, asm1, carrier, first):
    """An aerated tank, and a digester with ``carrier`` before or after it in the
    flow, which the plant lists before it (``first``) or after it."""
    make, downstream = CARRIERS[carrier]
    plant = Plant("sludge", time_unit="d")
    units = [make(adm1), _digester(adm1)]
    for unit in units if first else units[::-1]:
        plant.add_unit(unit)
    plant.add_unit(MixerUnit("blend", ["in"], adm1))
    plant.add_unit(CSTRUnit("tank", asm1, 1000.0, ["in"], conditions={"T": 293.15}))
    plant.add_influent("sludge", InfluentSeries.constant(adm1, Q=Q_FEED, **INFLUENT), to="blend.in")
    plant.add_influent("sewage", InfluentSeries.constant(asm1, Q=2000.0, SNH=30.0), to="tank.in")
    if downstream:
        plant.connect("blend.out", "dig")
        plant.connect("dig.effluent", "x.in")
    else:
        plant.connect("blend.out", "x.in")
        plant.connect("x.out", "dig")
    plant.register_stream("effluent", "tank.out")
    return plant


def _digester_state(adm1, **changes):
    C = np.asarray(adm1.default_concentrations()).copy()
    for name, value in {**REFERENCE_SS, **changes}.items():
        C[adm1.species_index[name]] = value
    return jnp.asarray(C)


def _held(plant, state):
    return PlantSolution(
        t=jnp.array([0.0, 1.0]), state=jnp.tile(state, (2, 1)), plant=plant, params=plant.default_parameters()
    )


@pytest.mark.parametrize("carrier", CARRIERS)
def test_a_unit_that_carries_an_adm1_stream_is_not_taken_for_the_digester(adm1, asm1, carrier):
    """Listed before the digester, a storage tank gave its own contents' methane
    and volume without a word, and the others raised an error."""
    figures = []
    for first in (False, True):
        plant = _plant(adm1, asm1, carrier, first)
        assert [n for n in plant.list_units() if is_digester(plant.units[n])] == ["dig"]
        assert digester_unit_name(plant) == "dig"
        sol = _held(plant, plant.initial_state(overrides={"dig": _digester_state(adm1)}))
        ev = evaluate_plant(plant, sol)
        assert ev.digester["methane"] == digester_gas(plant, sol).methane_production()
        figures.append([ev.digester["methane"], ev.digester["heating"], ev.energy["mixing"]])
    # The digester is always mixed: 24 h x 0.005 kW/m3, with the unaerated tank.
    assert figures[0][2] == pytest.approx(24.0 * 0.005 * (V_LIQ + 1000.0), rel=1e-12)
    assert figures[0][0] == pytest.approx(1065.3, rel=1e-4)
    np.testing.assert_allclose(figures[1], figures[0], rtol=1e-12)


def test_the_methanogen_check_sees_every_digester_and_no_other_unit(adm1):
    """Two digesters fed by a splitter, both without acetate consumers."""
    plant = Plant("two", time_unit="d")
    plant.add_unit(RatioSplitter("split", adm1, {"a": 0.5, "b": 0.5}))
    for name in ("a", "b"):
        plant.add_unit(_digester(adm1, name, V_LIQ / 2))
        plant.connect(f"split.{name}", name)
    plant.add_influent("sludge", InfluentSeries.constant(adm1, Q=Q_FEED, **INFLUENT), to="split")
    empty = _digester_state(adm1, X_ac=0.0)
    state = plant.initial_state(overrides={"a": empty, "b": empty})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_returned_state(plant, state, plant.default_parameters(), 0.0, stacklevel=1)
    text = " ".join(str(w.message) for w in caught if issubclass(w.category, MethanogensNotGrowingWarning))
    assert "unit 'a'" in text and "unit 'b'" in text and "unit 'split'" not in text
