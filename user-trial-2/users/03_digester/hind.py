"""16 weeks with each week's own feed flow, VS and temperature, start at steady state for week 1."""
from scen import *
import datetime as dt
d = np.array([dt.date.fromisoformat(r["week_of"]).toordinal() for r in rows], float); d -= d[0]
vsw = 10*lab["feed_TS_pct"]*lab["feed_VS_pct_of_TS"]/100
x = jnp.array(X["KS_0.25"]); C, q = build(x, .25, "KS")
Cw = jnp.stack([feed(*x[:3], x[3]/100, vs=v) for v in vsw])
s0 = p.steady_state(params=q, design=D(Qm, C)).state
p.remove_influent("sludge")
p.add_influent("sludge", ap.InfluentSeries(t=jnp.array(d+3.5), Q=jnp.array(lab["feed_m3_per_d"]), C=Cw, model=m), to="digester.feed")
sol = p.solve(t_span=(0., 119.), t_eval=np.arange(0, 119.), y0=s0, params=q)
o = np.array(outputs(sol.state, q)); h = pH(sol.state, q); tt = np.arange(0, 119.)
M = np.array([np.r_[o[(tt >= a) & (tt < a+7)].mean(0), h[(tt >= a) & (tt < a+7)].mean()] for a in d])
print("week        " + "  ".join(k[:16] for k in KEYS))
for i, r in enumerate(rows): print(r["week_of"], "  ".join(f"{lab[k][i]:7.2f}/{M[i,j]:7.2f}" for j, k in enumerate(KEYS)))
for j, k in enumerate(KEYS):
    e = M[:, j]-lab[k]; print(f"{k:40} bias {e.mean():8.2f} rmse {np.sqrt((e**2).mean()):7.2f} lab sd {lab[k].std(ddof=1):7.2f} corr {np.corrcoef(M[:,j],lab[k])[0,1]:.2f}")
