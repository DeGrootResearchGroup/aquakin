"""An SBR state aquakin 0.6.0 saved part-way through a cycle restarts settled.

``InterfaceSettling`` has a state 0.6.0 did not: the solids left in the clarified
zone (``supernatant.ratio``). Left at its initial value, that of a mixed tank, the
clear water of the saved tank came out as dirty as its sludge.
"""

import warnings
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import (
    InfluentSeries,
    InterfaceSettling,
    LayeredSettling,
    Plant,
    SBRPhase,
    SBRUnit,
)
from aquakin.study import read_named_values, read_trajectory, run_study
from tests.helpers import write_study

SAVED = Path(__file__).parents[1] / "fixtures" / "sbr_state_0_6_0.yaml"
SOLIDS = ("XI", "XS", "XB_H", "XB_A", "XP")


@pytest.fixture
def plant(asm1):
    """The plant 0.6.0 ran, its cycle placed so that t = 0 is the start of the
    decant the state was saved at."""
    phases = [
        SBRPhase("fill", 0.1, feed=True), SBRPhase("react", 0.3, kla=240.0),
        SBRPhase("settle", 0.1, settle=True), SBRPhase("decant", 0.1, decant=True),
        SBRPhase("idle", 0.05),
    ]  # fmt: skip
    sbr = SBRUnit(
        "sbr", asm1, phases, full_volume=1000.0, feed_flow=5000.0, decant_flow=5000.0,
        settling=InterfaceSettling(v_settle=400.0, area=200.0), particulate_species=[*SOLIDS, "XND"],
        initial_fraction=0.5, conditions={"T": 293.15}, feed="storage", storage_volume=600.0,
        cycle_origin=-0.5,
    )  # fmt: skip
    plant = Plant("sbr_plant", time_unit="d")
    plant.add_unit(sbr)
    feed = InfluentSeries.constant(asm1, Q=769.0, SS=60.0, XS=100.0, XI=50.0, SNH=25.0, SALK=5.0, SI=30.0)
    plant.add_influent("feed", feed, to="sbr.feed")
    plant.register_stream("effluent", "sbr.effluent")
    return plant


def test_a_state_0_6_0_saved_after_a_settle_decants_clear_water(plant):
    saved = read_named_values(SAVED)
    with pytest.warns(UserWarning, match=r"unit 'sbr' leaves out .* 'supernatant\.ratio' = 9\.884e-05"):
        y0 = plant.state_from_named(saved)
    effluent = plant.solve((0.0, 0.1), y0=y0, t_eval=jnp.linspace(0.0, 0.09, 10)).stream("effluent")
    solids = sum(np.asarray(effluent.C_named(s)) for s in SOLIDS)
    # The clear zone of a tank settled from mixed, whose solids the decant does not change:
    # 0.079 g/m3, where the tank holds 802. (0.6.0 decanted 0.117 on average: it let
    # the clear water thicken with the sludge below it.)
    clear = (1.0 - saved["sbr"]["clarity"]) * sum(saved["sbr"][s] for s in SOLIDS)
    np.testing.assert_allclose(solids, clear, rtol=0.02)


def test_a_study_started_from_that_state_decants_clear_water(plant, tmp_path):
    plant.to_spec(tmp_path / "flowsheet.yaml")
    (tmp_path / "start.yaml").write_text(SAVED.read_text())
    study = {
        "kind": "simulate",
        "initial_state": "../../start.yaml",
        "time": {"t_span": [0, 0.1], "t_eval": {"start": 0, "stop": 0.1, "num": 11}},
        "streams": ["effluent"],
    }
    folder = write_study(tmp_path, "restart", study)
    with pytest.warns(UserWarning, match="leaves out what an earlier aquakin did not save"):
        run_study(folder)
    _, effluent = read_trajectory(folder / "results" / "streams.csv", ["effluent.XB_H"])
    assert np.max(effluent["effluent.XB_H"]) < 1.0  # the tank holds 520.8


def test_a_state_that_gives_the_ratio_or_a_base_is_read_as_it_is(plant):
    saved = read_named_values(SAVED)["sbr"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        given = plant.state_from_named({"sbr": {**saved, "supernatant.ratio": 0.2}})
        assert float(plant.named_state(given)["sbr"]["supernatant.ratio"]) == 0.2
        # An edit to a known state keeps that state's ratio.
        edited = plant.state_from_named({"sbr": {"clarity": 0.5}}, base=given)
        assert float(plant.named_state(edited)["sbr"]["supernatant.ratio"]) == 0.2
        # A partial state that says nothing of the settling is mixed, as before.
        partial = plant.state_from_named({"sbr": {"XB_H": 100.0}})
        assert float(plant.named_state(partial)["sbr"]["supernatant.ratio"]) == 1.0


def test_a_layered_settling_state_is_read_as_it_is():
    """Its states are those 0.6.0 had, so nothing is worked out for it."""
    settling = LayeredSettling(n_layers=4, v_settle=200.0, area=200.0)
    assert settling.missing_state({"V": 500.0}) == {}
