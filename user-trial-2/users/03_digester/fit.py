from model import *
import json, time, sys
Y = jnp.array([lab[k].mean() for k in KEYS[:5]]); S = jnp.array([lab[k].std(ddof=1)/4 for k in KEYS[:5]])
def build(x, k_hyd, mode):
    ch, pr, li, cat, lf = x
    kw = {"K_S_ac": .15*jnp.exp(lf)} if mode == "KS" else {"k_m_ac": 8*jnp.exp(lf)}
    return feed(ch, pr, li, cat/100), par(k_hyd=k_hyd, **kw)
def res(x, y0, k_hyd, mode):
    C, q = build(x, k_hyd, mode)
    s = p.steady_state(params=q, y0=y0, design={"influent": {"sludge": {"Q": jnp.array(Qm), "C": C}}})
    return (outputs(s.state, q)-Y)/S, s.state
out = {}
for mode in ("KS", "km"):
    for kh in (.25, .15, .5, 10.):
        t = time.time(); x = jnp.array([.30, .30, .12, .5, .3 if mode == "KS" else -.3]); y0 = jnp.asarray(p.initial_state())
        f = jax.jit(lambda x, y0: (jax.jacfwd(lambda z: res(z, y0, kh, mode)[0])(x),)+res(x, y0, kh, mode))
        for i in range(14):
            J, r, y0 = f(x, y0); dx = jnp.clip(jnp.linalg.solve(J, -r), jnp.array([-.1,-.1,-.05,-1,-.4]), jnp.array([.1,.1,.05,1,.4])); x = x+dx
            if float(jnp.abs(r).max()) < 1e-3: break
        C, q = build(x, kh, mode)
        ss = p.steady_state(params=q, design={"influent": {"sludge": {"Q": jnp.array(Qm), "C": C}}})
        print(mode, kh, "it", i, "x", np.round(np.array(x), 4), "degradable VS", round(float(x[:3].sum()), 3), "maxres", float(jnp.abs(r).max()),
              "out", np.round(np.array(outputs(ss.state, q)), 1), "pH", pH(ss.state, q).round(3), "conv", ss.converged, round(time.time()-t, 1), "s", flush=True)
        out[f"{mode}_{kh}"] = [float(v) for v in x]
json.dump(out, open("fit.json", "w"), indent=1)
