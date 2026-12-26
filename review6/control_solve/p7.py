from ifas_do_loop_default_solve import *
def b2(kind):
    p = build(); 
    if kind != "do": p.units["tank"].aeration = Aeration(kla=float(kind))
    return p
for k in ("do", "200"):
    p = b2(k); s = p.solve((0., 60.), integrator=IntegratorConfig(colored_jacobian=False)); y = np.asarray(s.state[-1])
    print(k, "drift", float(abs(p.derivative(s.state[-1])).max()))
    for lab, f in (("ptc", lambda: p.steady_state()), ("fwd", lambda: p.run_to_steady_state())):
        try:
            r = f(); e = abs(np.asarray(r.state)-y)/(abs(y)+1e-3); print("  ", lab, r.converged, r.method, r.residual, "vs 60 d", e.max(), p._describe_state_index(int(e.argmax())))
        except Exception as ex: print("  ", lab, str(ex)[:150])
