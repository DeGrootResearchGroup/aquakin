import os, sys, warnings
import numpy as np, aquakin, jax.numpy as jnp
Y='''
model: {name: decay2, version: "1.0", description: t, references: []}
species:
  - {name: A, description: a, units: g_COD/m3, default_concentration: 0.0, composition: {COD: 1.0}}
  - {name: B, description: b, units: g_COD/m3, default_concentration: 0.0, composition: {COD: 1.0}}
conditions:
  - {name: T, description: t, units: K, default: 293.15}
reactions:
  - name: r1
    description: d
    rate: "k * [A]"
    parameters: {k: {value: 2.0, units: "d-1", bounds: [1.0e-3, 100.0]}}
    stoichiometry: {A: -1, B: 1}
'''
f=os.path.join(os.path.dirname(os.path.abspath(__file__)),'decay2.yaml'); open(f,'w').write(Y)
model=aquakin.load_model_from_file(f)
