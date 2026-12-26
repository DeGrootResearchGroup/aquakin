"""Shared: a three-species chain with a closed form, and an independent objective."""
import os, tempfile, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import aquakin
from aquakin import OptimizerConfig, PriorConfig, FreeICConfig, LaplaceConfig, SolverSettings

YAML = """
model:
  name: chain3
  version: "1.0"
  description: "A -> f B + (1-f) D; B -> D"
  references: []
species:
  - {name: A, description: a, units: g/m3, default_concentration: 10.0}
  - {name: B, description: b, units: g/m3, default_concentration: 1.0}
  - {name: D, description: d, units: g/m3, default_concentration: 0.0}
conditions:
  - {name: T, description: temp, units: K, default: 293.15}
parameters:
  f: {value: 0.5, units: "-"}
  k1: {value: 0.3, units: "1/d"}
  k2: {value: 0.1, units: "1/d"}
reactions:
  - name: r
    description: one
    rate: "f * k1 * [A]"
    stoichiometry: {A: -1, B: 1}
  - name: s
    description: two
    rate: "(1 - f) * k1 * [A]"
    stoichiometry: {A: -1, D: 1}
  - name: q
    description: three
    rate: "k2 * [B]"
    stoichiometry: {B: -1, D: 1}
"""
def load(text=YAML):
    fd, p = tempfile.mkstemp(suffix=".yaml"); os.write(fd, text.encode()); os.close(fd)
    return aquakin.load_model_from_file(p)

TIGHT = SolverSettings(rtol=1e-8, atol=1e-9, integrator=aquakin.IntegratorConfig(order=5))

def chain(t, p, C0):
    f, k1, k2 = p; A0, B0, D0 = C0
    t = np.asarray(t, float)
    ea, eb = np.exp(-k1*t), np.exp(-k2*t)
    g = k1*t*ea if abs(k1-k2) < 1e-12 else -k1*ea*np.expm1(-(k2-k1)*t)/(k2-k1)
    A = A0*ea; B = B0*eb + f*A0*g
    return np.stack([A, B, A0+B0+D0-A-B], axis=1)
