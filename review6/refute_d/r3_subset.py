"""Finding 3. Reference: Schur complement with the pseudo-inverse of the nuisance block, by numpy; equivalently, the
variance of a in the least-squares problem with the undetermined nuisance dropped."""
import os, sys
sys.path.insert(0, os.environ.get("AQ_ROOT", "/home/user/aquakin"))
import numpy as np, jax.numpy as jnp, aquakin, tempfile
print(aquakin.__file__)
rng = np.random.default_rng(5); names = ["a", "n1", "n2"]
def ref(J):
    N = J[:, 1:]; r = J[:, 0] - N @ (np.linalg.pinv(N, rcond=1e-9) @ J[:, 0]); return np.log(r @ r)
G = rng.normal(size=(9, 3))
for lab, J in (("regular", G), ("n2 not seen", G*[1, 1, 0]), ("n2 = n1", G[:, [0, 1, 1]]), ("n2 = 3 n1", G[:, [0, 1, 1]]*[1, 1, 3]), ("n2 = .1 n1", G[:, [0, 1, 1]]*[1, 1, .1])):
    F = J.T @ J
    print(f"{lab:12s} right D {ref(J):.4f} got", {c: aquakin.design_criterion(F, c, subset=["a"], names=names) for c in ("D", "A", "E")})
# a user's case: A decays by k1, C by k2; which experiment is best for k1 alone? some do not measure C
Y = """
model: {name: two, version: "1.0", description: "A, C decay", references: []}
species: [{name: A, units: mg/L}, {name: C, units: mg/L}]
conditions: [{name: T, units: K, default: 293.15}]
reactions:
  - {name: r1, rate: "k1*[A]", parameters: {k1: {value: 0.2, units: "s-1"}}, stoichiometry: {A: -1}}
  - {name: r2, rate: "k2*[C]", parameters: {k2: {value: 0.1, units: "s-1"}}, stoichiometry: {C: -1}}
"""
f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False); f.write(Y); f.close()
m = aquakin.load_model_from_file(f.name); R = aquakin.BatchReactor(m, m.default_conditions()); t = np.linspace(1, 10, 6)
import itertools
sigs = {("A",): .3, ("A", "C"): .1, ("A", "x"): .01, ("A", "C", "x"): .05}
E = [aquakin.Experiment(jnp.array([1., 1.]), t, s, observed_species=[o for o in k if o != "x"]) for k, s in sigs.items()]
S = [np.log(((t*np.exp(-.2*t)/s)**2).sum()) for s in sigs.values()]
for order in ([0, 1, 2, 3], [2, 0, 3, 1], [1, 2, 3, 0]):
    rk = aquakin.rank_experiments(R, [E[i] for i in order], ["r1.k1", "r2.k2"], subset=["r1.k1"])
    print("candidates", order, "got order", [(order[c.index], round(c.value, 3)) for c in rk], "| right", [(int(i), round(S[i], 3)) for i in np.argsort(S)[::-1]])
