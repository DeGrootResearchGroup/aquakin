"""Regression tests for #1520: lumped TSS double-scaling in mixed-unit models."""

from __future__ import annotations

import numpy as np
import yaml

from aquakin.core.compiler import compile_model
from aquakin.plant._constants import lumped_tss_state
from aquakin.plant.metrics import effluent_quality_index
from aquakin.plant.takacs import TakacsClarifier
from aquakin.schema.model_spec import ModelSpec

_MIXED_TSS_YAML = """
model: {name: mixed_unit_tss_1520, version: "1.0", description: "mixed-unit lumped XTSS", references: []}
species:
  - {name: SNO, description: "Nitrate", default_concentration: 0.0, units: "g/m3"}
  - {name: SND, description: "Soluble organic N", default_concentration: 0.0, units: "g/m3"}
  - {name: SNH, description: "Ammonia", default_concentration: 0.0, units: "g/m3"}
  - {name: XND, description: "Particulate organic N", default_concentration: 0.0, units: "kg/m3"}
  - {name: SS, description: "Readily biodegradable", default_concentration: 0.0, units: "g/m3"}
  - {name: SI, description: "Soluble inert", default_concentration: 0.0, units: "g/m3"}
  - {name: XI, description: "Particulate inert", default_concentration: 0.0, units: "kg/m3"}
  - {name: XS, description: "Slowly biodegradable", default_concentration: 0.0, units: "kg/m3"}
  - {name: XB_H, description: "Heterotrophs", default_concentration: 0.1, units: "kg COD/m3"}
  - {name: XB_A, description: "Autotrophs", default_concentration: 0.0, units: "kg/m3"}
  - {name: XP, description: "Products", default_concentration: 0.0, units: "kg/m3"}
  - {name: XTSS, description: "Total suspended solids", default_concentration: 75.0, units: "g/m3"}
parameters:
  i_XB: {value: 0.086, units: "g/g"}
  i_XP: {value: 0.06, units: "g/g"}
  k: {value: 0.0, units: "1/d"}
reactions:
  - {name: r_xnd, rate: "k * [XND]", stoichiometry: {XND: -1.0, XTSS: 0.0}}
  - {name: r_xi, rate: "k * [XI]", stoichiometry: {XI: -1.0, XTSS: -750.0}}
  - {name: r_xs, rate: "k * [XS]", stoichiometry: {XS: -1.0, XTSS: -750.0}}
  - {name: r_xbh, rate: "k * [XB_H]", stoichiometry: {XB_H: -1.0, XTSS: -750.0}}
  - {name: r_xba, rate: "k * [XB_A]", stoichiometry: {XB_A: -1.0, XTSS: -750.0}}
  - {name: r_xp, rate: "k * [XP]", stoichiometry: {XP: -1.0, XTSS: -750.0}}
"""


def _mixed_unit_tss_model():
    return compile_model(ModelSpec.model_validate(yaml.safe_load(_MIXED_TSS_YAML)))


def test_effluent_quality_index_does_not_double_scale_lumped_tss():
    model = _mixed_unit_tss_model()
    assert lumped_tss_state(model) == "XTSS"

    t = np.array([0.0, 1.0])
    C = np.zeros((2, model.n_species))
    C[:, model.species_index["XB_H"]] = 0.1  # 0.1 kg/m3 -> 75 g TSS/m3
    C[:, model.species_index["XTSS"]] = 75.0
    Q = np.array([1.0, 1.0])

    # EQI TSS weight is 2.0 per g/m3. Double-scaling raw kg/m3 inputs before
    # applying lumped TSS weights (750 g TSS / kg XBH) inflates TSS by 1000x.
    eqi = float(effluent_quality_index(t, C, Q, model))
    assert eqi < 1e4, f"EQI inflated by lumped TSS double-scaling: {eqi}"


def test_takacs_equal_solids_per_tss_helper_is_finite():
    model = _mixed_unit_tss_model()
    clarifier = TakacsClarifier(
        name="cl",
        model=model,
        area=10.0,
        height=4.0,
        n_layers=6,
        particulate_species=["XB_H", "XB_A", "XP"],
        underflow_Q=50.0,
    )
    helper = clarifier._equal_solids_per_tss()
    assert helper.shape == (len(clarifier._part_indices),)
    assert np.all(np.isfinite(helper))
