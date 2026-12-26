"""wmse with relative weights on mol/L data: the objective scale of loss="mse" is not applied."""
from common import *
m = aquakin.load_model("ozone_bromate"); r = aquakin.BatchReactor(m, m.default_conditions())
N = "O3_decay_OH.k_dec"; i = m.param_index[N]; p = m.default_parameters(); C0 = m.default_concentrations(); t = np.linspace(30., 600., 12)
y = np.asarray(r.solve(C0, t_span=(0., 600.), t_eval=t, params=p.at[i].set(1.6*p[i])).C_named("O3"))
for loss, s in (("mse", None), ("wmse", 1.0), ("wmse", np.where(t < 100, 1., 2.)), ("wmse", 1e-6)):
    f = aquakin.calibrate(r, C0, y, t, [N], observed_species=["O3"], loss=loss, sigma=s, laplace=False)
    print(loss, "sigma", "none" if s is None else np.unique(s), f"got {f.params_named[N]:.5g} right {1.6*float(p[i]):.5g} start {float(p[i]):.5g} converged {f.converged} n_iter {f.n_iter}")
