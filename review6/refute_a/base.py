"""Own model for the refutation scripts: A -> B, rate k [A], decay of B with q. Closed forms below."""
import os, tempfile, warnings, numpy as np, aquakin
Y = """
model: {name: ab, version: "1.0", description: "A to B to C", references: []}
species:
  - {name: A, description: a, units: g/m3, default_concentration: 20.0}
  - {name: B, description: b, units: g/m3, default_concentration: 0.0}
  - {name: C, description: c, units: g/m3, default_concentration: 0.0}
conditions:
  - {name: T, description: temp, units: K, default: 293.15}
parameters:
  k: {value: 0.6, units: "1/d", transform: positive_log}
  q: {value: 0.2, units: "1/d", transform: positive_log}
reactions:
  - {name: r, description: one, rate: "k * [A]", stoichiometry: {A: -1, B: 1}}
  - {name: s, description: two, rate: "q * [B]", stoichiometry: {B: -1, C: 1}}
"""
def model():
    p = tempfile.mkdtemp() + "/ab.yaml"; open(p, "w").write(Y); return aquakin.load_model_from_file(p)
def exact(t, k, q, A0, B0=0.):
    A = A0*np.exp(-k*t); B = B0*np.exp(-q*t) + k*A0*(np.exp(-k*t)-np.exp(-q*t))/(q-k); return np.stack([A, B], 1)
def fit(*a, **k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: f = aquakin.calibrate(*a, **k)
        except Exception as e: return None, f"{type(e).__name__}: {str(e)[:160]}"
    return f, [f"{x.category.__name__}: {str(x.message)[:110]}" for x in w]
