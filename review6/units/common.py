"""Tiny conserving model used by the scripts here: X -kh-> A -k-> B, all in gCOD/m3 (A+B+X conserved)."""
import os, tempfile, warnings
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR","/tmp/claude-0/s/258095737608/scratchpad/jaxcache")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS","0")
import numpy as np, jax, jax.numpy as jnp
import aquakin
from aquakin.plant import *
import aquakin.plant as ap
Y="""
model: {name: tiny, version: "1.0", description: tiny, references: []}
species:
  - {name: A, description: a, units: gCOD/m3, default_concentration: 100.0, phase: soluble, composition: {COD: 1.0}}
  - {name: B, description: b, units: gCOD/m3, default_concentration: 0.0, phase: soluble, composition: {COD: 1.0}}
  - {name: X, description: x, units: gCOD/m3, default_concentration: 200.0, phase: particulate, composition: {COD: 1.0}}
  - {name: XI, description: tracer, units: gCOD/m3, default_concentration: 0.0, phase: particulate, composition: {COD: 1.0}}
  - {name: SI, description: tracer, units: gCOD/m3, default_concentration: 0.0, phase: soluble, composition: {COD: 1.0}}
conditions:
  - {name: T, description: t, units: K, default: 293.15}
reactions:
  - name: r1
    description: decay
    rate: "k * [A]"
    parameters: {k: {value: %s, units: "d-1", bounds: [0.0, 1000.0]}}
    stoichiometry: {A: -1, B: 1}
  - name: r2
    description: hyd
    rate: "kh * [X]"
    parameters: {kh: {value: %s, units: "d-1", bounds: [0.0, 1000.0]}}
    stoichiometry: {X: -1, A: 1}
"""
def tiny(k=2.0,kh=0.5):
    f=tempfile.NamedTemporaryFile("w",suffix=".yaml",delete=False); f.write(Y%(k,kh)); f.close()
    return aquakin.load_model_from_file(f.name) if hasattr(aquakin,"load_model_from_file") else aquakin.load_model(f.name)
