from common import *
from aquakin import Aeration, IntegratorConfig
exec(open("/tmp/claude-0/s/258095737608/scratchpad/r6/control_solve/ifas_do_loop_default_solve.py").read().split("for lab, kw")[0].split("IntegratorConfig\n")[1])
p = build(); r = p.steady_state(fallback=False); d = p.derivative(r.state); i = np.argsort(-abs(np.asarray(d)/(abs(r.state)+1e-6)))[:4]
print(aquakin.__file__[-60:], r.converged, r.iterations, r.residual, [(p._describe_state_index(int(j)), float(r.state[j]), float(d[j])) for j in i])
r2 = p.steady_state(max_iter=3000, fallback=False); print(r2.converged, r2.iterations, r2.residual)
s = p.solve((0., 60.), t_eval=jnp.linspace(59., 60., 11), integrator=IntegratorConfig(colored_jacobian=False)); print(np.asarray(s.state)[:, [7, -1]] if 0 else np.asarray(p.stream(s, "tank.out").C_named("SO")), np.asarray(s.state[:, -1]))
