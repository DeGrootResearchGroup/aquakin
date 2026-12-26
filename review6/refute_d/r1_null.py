"""Finding 1. Reference: k and X enter only as k*X, so (c*k, X/c) fits identically for every c (shown
numerically for c = 10): neither has a finite std. AQ_ROOT picks another copy of the package."""
import os, sys, warnings, tempfile
sys.path.insert(0, os.environ.get("AQ_ROOT", "/home/user/aquakin"))
import numpy as np, jax.numpy as jnp, aquakin
print(aquakin.__file__)
def model(txt):
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False); f.write(txt); f.close()
    return aquakin.load_model_from_file(f.name)
# photolysis: rate = phi * I * [A], quantum yield phi and photon-rate factor I, both rate parameters, default transform (none)
Y = """
model: {{name: photo, version: "1.0", description: "phi*I*[A]", references: []}}
species: [{{name: A, units: mg/L, default_concentration: 1.0}}]
conditions: [{{name: T, units: K, default: 293.15}}]
reactions:
  - name: r
    rate: "phi*Ip*[A]"
    parameters: {{phi: {{value: {phi}, units: "-"}}, Ip: {{value: {Ip}, units: "s-1"}}}}
    stoichiometry: {{A: -1}}
"""
t = np.linspace(1, 20, 12)
for phi, Ip in ((.5, .2), (.05, 2.), (.01, 10.), (.003, 33.3333), (1e-4, 1000.), (50., .002)):
    m = model(Y.format(phi=phi, Ip=Ip)); R = aquakin.BatchReactor(m, m.default_conditions())
    names = ["r.phi", "r.Ip"]; C0 = jnp.array([1.])
    p = m.default_parameters(); i = [m.param_index[n] for n in names]
    q = p.at[i[0]].multiply(10.).at[i[1]].divide(10.)
    same = float(abs(R.solve(C0, (0., 20.), jnp.asarray(t), params=p).C - R.solve(C0, (0., 20.), jnp.asarray(t), params=q).C).max())
    F = aquakin.fisher_information(R, aquakin.Experiment(C0, t, .02), names)
    rep = aquakin.identifiability(F)
    y = np.exp(-phi*Ip*t) + .02*np.random.default_rng(1).normal(size=12)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            fit = aquakin.calibrate(R, C0, y[:, None], t, names, loss="nll", sigma=.02, optimizer=aquakin.OptimizerConfig(method="gauss_newton"), laplace=aquakin.LaplaceConfig(method="gauss_newton"))
            fs = {k: (float(f"{fit.params_named[k]:.3g}"), float(f"{v:.3g}")) for k, v in fit.params_named_std.items()}
        except Exception as e: fs = repr(e)[:100]
    print(f"phi={phi:g} Ip={Ip:g}: curves for c=1 and c=10 differ by {same:.1e}")
    print("   identifiability rel std", {k: float(f"{v:.3g}") for k, v in rep.relative_std.items()}, "| flagged", [d.loadings for d in rep.unidentifiable], "| corr", np.round(rep.correlation[0, 1], 3))
    print("   calibrate (value, std)", fs, "|", [str(x.message)[:110] for x in w if "identif" in str(x.message) or "determin" in str(x.message)])
