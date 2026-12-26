"""Finding 6. One experiment, samples free; does a search end or crash? Every start and window is legal."""
import os, sys, tempfile, collections
sys.path.insert(0, os.environ.get("AQ_ROOT", "/home/user/aquakin"))
import numpy as np, jax.numpy as jnp, aquakin
print(aquakin.__file__)
Y = """
model: {name: abc, version: "1.0", description: "A->B->C", references: []}
species: [{name: A, units: mg/L}, {name: B, units: mg/L}]
conditions: [{name: T, units: K, default: 293.15}]
reactions:
  - {name: r1, rate: "k*[A]", parameters: {k: {value: 0.3, units: "s-1"}}, stoichiometry: {A: -1, B: 1}}
  - {name: r2, rate: "k*[B]", parameters: {k: {value: 0.1, units: "s-1"}}, stoichiometry: {B: -1}}
"""
f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False); f.write(Y); f.close()
m = aquakin.load_model_from_file(f.name); R = aquakin.BatchReactor(m, m.default_conditions())
rng = np.random.default_rng(0); n = collections.Counter(); bad = []
for j in range(24):
    c = ("D", "A", "E", "modified_E")[j % 4]; hi = (20., 40., 80.)[j % 3]; gap = (0., .5, 2.)[(j//3) % 3]
    k = 3; t = np.sort(rng.uniform(.5, hi/2, k)) + 2.1*np.arange(k)
    try:
        r = aquakin.optimize_experiment(R, aquakin.Experiment(jnp.array([1., 0.]), t, .02, observed_species=["B"]), ["r1.k", "r2.k"], criterion=c, time_bounds=(.1, hi), min_spacing=gap)
        n["success" if r.success else "not converged"] += 1
    except Exception as e:
        s = str(e); key = "saveat" if "saveat" in s or "increasing" in s else type(e).__name__; n[key] += 1; bad.append((c, hi, gap, np.round(t, 2).tolist(), type(e).__name__))
print(dict(n)); [print("  ", b) for b in bad]
