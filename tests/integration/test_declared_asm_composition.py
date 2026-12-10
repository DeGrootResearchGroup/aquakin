"""The ASM family's declared composition reproduces the tables it replaced.

The ASM models' COD / N / P contents used to be built in code from role tables
keyed by species name. They are now declared in the model files as
expressions of the models' own parameters. ``tests/fixtures/
asm_composition_tables.json`` records what the code built, before it was
deleted: each model's table at its defaults and at three seeded parameter
vectors under both COD conventions, its measured-channel maps, and its
conservation findings. The declared tables must give the same numbers, to the
last bit: each expression performs the code's arithmetic in the code's order.
"""

import json

import numpy as np
import pytest

import aquakin
from aquakin.plant.measures import measure_map
from tests.conftest import FIXTURES

RECORD = json.loads((FIXTURES / "asm_composition_tables.json").read_text())
SHIPPED = [name for name in RECORD if not name.startswith("_") and ":" not in name]
BSM2_MODEL = "bsm2_project:asm1_bsm2"
CHANNELS = ("COD", "TN", "TKN", "NOx", "TP")


def _model(name):
    if name == BSM2_MODEL:
        from importlib.resources import files

        path = files("aquakin") / "projects" / "bsm2" / "models" / "asm1_bsm2.yaml"
        return aquakin.load_model_from_file(path)
    return aquakin.load_model(name)


@pytest.fixture(scope="module", params=[*SHIPPED, BSM2_MODEL])
def case(request):
    return request.param, _model(request.param), RECORD[request.param]


def _nonzero(table):
    """The table without zero contents: the code tables left those out."""
    return {sp: {q: v for q, v in c.items() if v != 0.0} for sp, c in table.items()}


def test_the_record_covers_every_model_that_had_a_code_table():
    assert sorted(SHIPPED) == sorted(
        [
            "asm1",
            "asm1_ammonia_limitation",
            "asm2d",
            "asm2d_tud",
            "asm3",
            "asm3_biop",
            "asm3_2step",
            "asm3_2step_n2o",
            "asm3_2step_anammox",
            "asm3_2step_comammox",
        ]
    )


def test_the_tables_are_the_recorded_ones_at_every_vector(case):
    _, model, record = case
    assert list(model.species) == record["species"]
    assert list(model.parameters) == record["parameters"]
    for vector, tables in zip(record["vectors"], record["tables"], strict=True):
        p = np.asarray(vector)
        for convention, table in tables.items():
            got = model.composition(params=p, electron_acceptor_cod=convention == "True")
            assert _nonzero(got) == table, convention


def test_the_measured_channels_are_the_recorded_ones(case):
    name, model, record = case
    for channel in CHANNELS:
        recorded = record["measure_maps"][channel]
        if "error" in recorded:
            with pytest.raises(KeyError, match="carries nothing measured as"):
                measure_map(model, (channel,))
            continue
        m = measure_map(model, (channel,))
        assert m.W[:, 0].tolist() == recorded["W"], (name, channel)
        assert list(m.params) == recorded["params"], (name, channel)
        assert m.theta0.tolist() == recorded["theta0"], (name, channel)
        assert m.dW[:, :, 0].tolist() == recorded["dW"], (name, channel)


def test_the_conservation_findings_are_the_recorded_ones(case):
    _, model, record = case
    assert [list(f) for f in model.check_conservation()] == record["conservation"]
