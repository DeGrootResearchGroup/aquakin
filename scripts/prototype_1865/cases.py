"""The three plants the #1865 measurements run on.

Each case gives ``(plant, params, y0, t_end)``: the state is a settled one, and
the window is the one #1841 measured (BSM2 3 d under the dry-weather influent,
Holten 1 d), with 7 d of BSM1's tanks and an ideal settler as the small plant. The start states
are cached as ``.npy`` under ``AQ_CASE_CACHE``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import jax.numpy as jnp
import numpy as np

import aquakin

CACHE = Path(os.environ.get("AQ_CASE_CACHE", "."))


def _cached(name, build):
    path = CACHE / f"{name}.npy"
    if not path.exists():
        np.save(path, np.asarray(build()))
    return jnp.asarray(np.load(path))


def bsm2():
    from _bsm2_window import bsm2_window

    plant, params, y0, _ = bsm2_window(CACHE / "bsm2_ss.npy")
    return plant, params, y0, 3.0


def holten():
    """WWTP Holten on the plant-wide bio-P level (518 states), from its
    nitrifying mixed liquor."""
    from tests.validation import plantwide_full_scale as fs

    folder = CACHE / "models"
    folder.mkdir(exist_ok=True)
    model = fs.model_with_organic_p(fs.HOLTEN_MAIN.organic_p, folder)
    plant, params = fs.build("Holten", model, fs.HOLTEN_MAIN)
    return plant, params, fs.start_state(plant, model, "nitrifying"), 1.0


def bsm1():
    """BSM1's five tanks with an ideal settler (65 states) under dry weather."""
    from aquakin.plant.bsm import build_bsm1
    from aquakin.plant.bsm.warmstart import bsm1_warm_start
    from aquakin.plant.influent import load_bsm1_influent

    model = aquakin.load_model("asm1")
    plant = build_bsm1(model, use_takacs=False)
    plant.add_influent("feed", load_bsm1_influent("dry", model))
    return plant, plant.default_parameters(), bsm1_warm_start(plant, model), 7.0


CASES = {"bsm2": bsm2, "holten": holten, "bsm1": bsm1}
