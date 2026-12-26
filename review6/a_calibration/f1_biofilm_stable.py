"""calibrate(BiofilmReactor, diff=DifferentiationConfig(method="stable")) integrates the bulk reaction
alone (no feed, dilution, layers, diffusion, frozen particulates) and returns a confident wrong rate.
Truth: a fed biofilm reactor with a negligible film area is a CSTR, whose A(t) is closed form;
data are that closed form at k1 = 0.3 (no solver used)."""
from common import *
import jax.numpy as jnp
m = load(); D, AIN, A0, K = 0.5, 10., 2., 0.3
t = np.linspace(.5, 10, 10)
ss = D*AIN/(D+K); y = ss + (A0-ss)*np.exp(-(D+K)*t)
C0 = np.array([A0, 0, 0])
for lab, av, diffn in (("negligible film", 1e-9, 1e-4), ("real film", 200., 1e-4)):
    r = aquakin.BiofilmReactor(m, m.default_conditions(), n_layers=4, thickness=5e-4, area_per_volume=av,
          diffusivity=diffn, boundary_layer=1e-4, feed=np.array([AIN, 0, 0]), dilution_rate=D)
    data = y if av < 1 else np.asarray(r.solve(C0, (0., 10.), t, params=jnp.array([.5, K, .1])).C[:, 0])
    print(lab, "max |solve - CSTR closed form|", abs(np.asarray(r.solve(C0, (0., 10.), t, params=jnp.array([.5, K, .1])).C[:, 0])-y).max())
    for meth in ("through_solve", "stable"):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            f = aquakin.calibrate(r, C0, data, t, ["k1"], observed_species=["A"], loss="nll", sigma="estimate",
                                  diff=aquakin.DifferentiationConfig(method=meth))
        print(f"  method={meth}: got k1 = {f.params_named['k1']:.4f} +/- {f.params_named_std['k1']:.1e}, right {K}; converged {f.converged}, sigma {f.sigma_estimate}, warnings {[str(x.message)[:90] for x in w]}")
