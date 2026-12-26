from fit_build import *
import json
X = json.load(open("fit.json"))
te = np.array([0,1,2,3,5,7,10,14,21,30,45,60,90,120.,200.])
D = lambda Q, C: {"influent": {"sludge": {"Q": jnp.array(float(Q)), "C": C}}}
def plant_at(Q, C):
    p.remove_influent("sludge")
    p.add_influent("sludge", ap.InfluentSeries.constant(m, Q=float(Q), **{s: float(C[i]) for s, i in ix.items() if float(C[i]) > 0}), to="digester.feed")
def scenario(tag, Q=165., T=35., traj=True, **tk):
    mode, kh = tag.split("_"); kh = float(kh)
    C, q0 = build(jnp.array(X[tag]), kh, mode); _, q1 = build(jnp.array(X[tag]), kh, mode, T=T, **tk)
    s0 = p.steady_state(params=q0, design=D(125, C)); s1 = p.steady_state(params=q1, y0=s0.state, design=D(Q, C))
    o0, o1 = (np.array(outputs(s.state, q)) for s, q in ((s0, q0), (s1, q1)))
    r = dict(base=o0, new=o1, pH0=pH(s0.state, q0)[0], pH1=pH(s1.state, q1)[0], ok=(s0.converged, s1.converged, s1.method))
    if traj:
        plant_at(Q, C); sol = p.solve(t_span=(0., 200.), t_eval=te, y0=s0.state, params=jnp.asarray(q1))
        r["t"] = np.array(outputs(sol.state, q1)); r["pHt"] = pH(sol.state, q1)
    return r
def show(name, r):
    f = lambda o: f"gas {o[0]:.0f} CH4 {o[0]*o[1]/100:.0f} ({o[1]:.1f}%) VFA {o[2]:.0f} alk {o[3]:.0f} TAN {o[4]:.0f}"
    print(f"{name:34} base {f(r['base'])} pH {r['pH0']:.2f}\n{'':34}  new {f(r['new'])} pH {r['pH1']:.2f} {r['ok']}", flush=True)
    if "t" in r:
        for t, o, h in zip(te, r["t"], r["pHt"]): print(f"      d{t:5.0f} gas {o[0]:6.0f} CH4 {o[0]*o[1]/100:6.0f} VFA {o[2]:6.0f} pH {h:.2f}")
