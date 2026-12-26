"""F2 in Plant.calibrate and adjoint_trajectory. Plant: the reviewer's 65-state schedule plant (wastage to a digester
from day 'start'). Data are made by the plant itself with bH x 1.3, noise-free: the digester's XB_H and SNH.
RIGHT: the fit returns 1.3 x default; adjoint_trajectory's d XB_H(T)/d y(0)[t4 XI, XB_H] = finite differences of y0."""
from rc import *
sys.path.insert(0, "/tmp/claude-0/s/258095737608/scratchpad/r6/control_solve")
from reverse_gradient_pump_started_later import build
from aquakin import DifferentiationConfig, OptimizerConfig
m = aquakin.load_model("asm1"); T = 15.; p = build(m, start="12"); y0 = p.initial_state(); P0 = p.default_parameters()
q = [n for n in p.parameter_names() if n.endswith("bH")][0]; k = p.parameter_index(q)
ts = jnp.linspace(13., T, 3); true = 1.3*float(P0[k])
s = p.solve(t_span=(0., T), t_eval=ts, params=P0.at[k].set(true)); d = p._state_layout["digester"][0]; ix = m.species_index
obs = np.stack([np.asarray(s.state[:, d+ix[c]]) for c in ("XB_H", "SNH")], 1)
print("truth", true, "start", float(P0[k]), flush=True)
for lab, ic in (("default", IntegratorConfig()), ("dense", IntegratorConfig(colored_jacobian=False))):
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            r = p.calibrate(obs, ts, [q], target="digester.out", observed_channels=["XB_H", "SNH"], t_span=(0., T), integrator=ic, optimizer=OptimizerConfig(max_iter=15), loss="relative_mse" if False else "mse")
        print("calibrate", lab, {a: float(b) for a, b in r.params_named.items() if a == q}, "loss", float(r.loss), "converged", getattr(r, "converged", None), "nfev", getattr(r, "n_iterations", None), [str(x.message)[:110] for x in w], flush=True)
    except Exception as e: print("calibrate", lab, type(e).__name__, str(e)[:250], flush=True)
i = d+ix["XB_H"]; js = [p._state_layout["t4"][0]+ix[c] for c in ("XB_H", "XS")]; te = jnp.asarray([0., T])
f = lambda y: float(p.solve(t_span=(0., T), y0=y, rtol=1e-8).state[-1][i])
print("RIGHT fd", [(f(y0.at[j].add(h))-f(y0.at[j].add(-h)))/(2*h) for j in js for h in (1.,)])
for lab, ic in (("default", IntegratorConfig()), ("dense", IntegratorConfig(colored_jacobian=False))):
    a = p.adjoint_trajectory(("digester", "XB_H"), (0., T), te, integrator=ic); lam = np.asarray(next(getattr(a, n) for n in ("lam", "adjoint", "state", "values") if hasattr(a, n)))
    print("adjoint_trajectory", lab, lam.reshape(len(te), -1, y0.size)[0][:, js] if lam.size % y0.size == 0 else lam.shape, flush=True)
