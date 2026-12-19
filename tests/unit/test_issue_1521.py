"""Regression tests for #1521: Takacs initial state when default solids X_f <= 0."""

from __future__ import annotations

import numpy as np
import yaml

from aquakin.core.compiler import compile_model
from aquakin.plant.takacs import TakacsClarifier
from aquakin.schema.model_spec import ModelSpec

_ZERO_SOLIDS_YAML = """
model: {name: zero_solids_1521, version: "1.0", description: "zero default solids", references: []}
species:
  - {name: S, description: "Soluble", default_concentration: 1.0, units: "g/m3"}
  - {name: X1, description: "Particulate 1", default_concentration: 0.0, units: "g/m3"}
  - {name: X2, description: "Particulate 2", default_concentration: 0.0, units: "g/m3"}
parameters:
  k: {value: 0.0, units: "1/d"}
reactions:
  - name: decay
    rate: "k * [X1]"
    stoichiometry: {X1: -1.0, S: 1.0}
"""


def test_takacs_zero_default_solids_initial_state_is_finite():
    model = compile_model(ModelSpec.model_validate(yaml.safe_load(_ZERO_SOLIDS_YAML)))
    clarifier = TakacsClarifier(
        name="cl",
        model=model,
        area=10.0,
        height=4.0,
        n_layers=6,
        particulate_species=["X1", "X2"],
        underflow_Q=50.0,
        init_underflow_Q=50.0,
        composition_mode="per_species",
    )
    y0 = np.asarray(clarifier.initial_state())
    assert np.all(np.isfinite(y0)), f"Non-finite values in initial_state: {y0}"
    assert np.allclose(clarifier._solids_per_tss, clarifier._equal_solids_per_tss())
