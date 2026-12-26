"""Finding 5. D-optimal pair of sampling times for S1 -> S2 -> S3 observed as S2, against a dense grid (numpy, closed-form
Bateman solution, central differences for the sensitivities). Starts are evenly spread, as a user would."""
import os, sys, tempfile, itertools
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
y = lambda t, a, b: a/(b-a)*(np.exp(-a*t)-np.exp(-b*t)); h = 1e-6; s = .02
g = np.linspace(.1, 60, 300)
J = np.c_[(y(g, .3+h, .1)-y(g, .3-h, .1))/2/h, (y(g, .3, .1+h)-y(g, .3, .1-h))/2/h]/s
D = 2*np.log(np.abs(np.outer(J[:, 0], J[:, 1])-np.outer(J[:, 1], J[:, 0]))+1e-300)
i, j = np.unravel_index(D.argmax(), D.shape); print("grid optimum", round(D.max(), 3), sorted([round(g[i], 2), round(g[j], 2)]))
for st in ((1., 5.), (5., 10.), (10., 20.), (20., 40.), (20., 30.), (30., 50.), (3., 30.)):
    r = aquakin.optimize_experiment(R, aquakin.Experiment(jnp.array([1., 0.]), np.array(st), s, observed_species=["B"]), ["r1.k", "r2.k"], time_bounds=(.1, 60.), min_spacing=.5)
    print("start", st, "got", round(r.value, 3), np.round(np.asarray(r.experiments[0].t_obs), 2), "success", r.success, "D-eff %.2f" % np.exp((r.value-D.max())/2))
