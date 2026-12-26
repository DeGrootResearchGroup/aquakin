from p2_defs import *
import time
for n, kw in (("free", {}), ("sat lo", dict(pi=P(setpoint=60.)))):
    for rt in (1e-6, 1e-9):
      for T in (1., 5., 20.):
        p = build(**kw); t0=time.time()
        try:
            d = p.solve(t_span=(0., T), t_eval=jnp.linspace(T/2, T, 6), rtol=rt); y = np.asarray(d.state)
            print(n, rt, T, "ok", y[:, p._state_layout["t2"][0]], y[:, p._state_layout["pi"][0]], round(time.time()-t0,1))
        except Exception as e: print(n, rt, T, str(e)[-600:])
