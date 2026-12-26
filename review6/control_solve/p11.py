"""(a) constant influent swapped for a varying one after a solve; (b) events vs hand-split solves."""
from p3_defs import *
from aquakin import Event
from aquakin.plant.influent import InfluentSeries, InfluentExpression
def loop(series, tol):
    p = Plant("p", time_unit="d", recycle_tol=tol); p.add_unit(MixerUnit("mix", ["f", "w", "b"], m)); p.add_unit(SetpointSplitter("s", m, {"b": 30.}, remainder_port="o")); p.add_unit(cstr("t", m, 5.))
    p.add_influent("f", series, to="mix.f"); p.add_influent("w", InfluentSeries.constant(m, {"S": 5.}, Q=10.), to="mix.w")
    for a, b in [("mix","s"),("s.b","mix.b"),("s.o","t")]: p.connect(a, b)
    return p
const = lambda: InfluentSeries.constant(m, {"A": 50.}, Q=10.)
vary = lambda: InfluentExpression(m, Q="10+9*sin(6*t)", composition={"A": 50.})
rec = lambda: InfluentSeries(model=m, t=jnp.array([0., 1., 2.]), Q=jnp.array([10., 40., 2.]), C=jnp.tile(jnp.array([50., 0, 0, 0]), (3, 1)))
for tol in ():
    for lab, new in (("expr", vary), ("record", rec)):
        p = loop(const(), tol); p.solve((0., 2.)); p.influents["f"] = new(); a = p.solve((0., 2.), t_eval=jnp.linspace(0, 2, 9), rtol=1e-8).state; b = loop(new(), tol).solve((0., 2.), t_eval=jnp.linspace(0, 2, 9), rtol=1e-8).state
        q = loop(new(), tol)  # exact: no loop
        print("swap", tol, lab, float(abs(a-b).max()))
ex = {k: Event(at_times=v[0], apply=v[1], name=k) for k, v in {"slug": ([.4, 1.3], lambda t, y, a: y.at[4].add(30.)), "wash": ([.7], lambda t, y, a: y.at[0:8].multiply(.5))}.items()}
p = build(); y = p.initial_state(); te = jnp.linspace(0., 2., 41)
for kw in ({}, dict(events=1)):
    if kw: s = p.solve((0., 2.), t_eval=te, rtol=1e-8, events=list(ex.values())); ev = np.asarray(s.state)
ts = [0., .4, .7, 1.3, 2.]; f = [None, ex["slug"], ex["wash"], ex["slug"]]; out = []
for i in range(4):
    if f[i]: y = f[i].apply(ts[i], y, None)
    g = [min(t, ts[i+1]) for t in np.asarray(te) if (t > ts[i]+1e-12 or i == 0) and t <= ts[i+1]+1e-12]
    s2 = p.solve((ts[i], ts[i+1]), y0=y, t_eval=jnp.array(g), rtol=1e-8); out.append(np.asarray(s2.state)); y = s2.state[-1]
print("events vs hand-split", abs(ev-np.concatenate(out)).max(), "log", s.events_log); audit(p, s)
# a state event on the sensed A tripping: relay dose; located time vs dense solution
r = p.solve((0., 2.), t_eval=te, rtol=1e-8, events=[Event(cond_fn=lambda t, y, a: y[4]-3., direction=1, apply=lambda t, y, a: y.at[7].add(100.), name="hi")])
tt = r.events_log; print("state event log", tt)
if tt: print("A at first firing (RIGHT 3):", float(p.solve((0., tt[0][0]), rtol=1e-9).state[-1][4]))
