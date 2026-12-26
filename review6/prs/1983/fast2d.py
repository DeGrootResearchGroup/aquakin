"""k1 fast decay A->B->Z at k1 /s and k2, tank of 10 min fed 1 g/m3, seconds clock, starting with A=1. RIGHT: closed form."""
from common import *
import fast
from fast import tank
Y="""
model: {{name: fd, version: "1.0", description: "fast decay", references: []}}
species:
  - {{name: A, description: a, units: g/m3, default_concentration: 1.0}}
  - {{name: B, description: a, units: g/m3, default_concentration: 0.0}}
conditions:
  - {{name: T, description: t, units: K, default: 293.15}}
reactions:
  - {{name: r1, description: d, rate: "k*[A]", parameters: {{k: {{value: {k}, units: {u}-1, bounds: [1.0e-20, 1.0e20]}}}}, stoichiometry: {{A: -1, B: +1}}}}
"""
def mk(k,u):
    open(f"fd_{SIDE}.yaml","w").write(Y.format(k=k,u=u)); return aquakin.load_model_from_file(f"fd_{SIDE}.yaml")
