"""An SBR (6 h cycle: fill 1.2 h, air 2.4, settle 1.2, decant 1.2) saved every 72, 36 or 18 min:
direct N2O far too high and no note. RIGHT = the solver's own integral (balance=True), agreeing with 30 s saves."""
exec(open("2062/n/h.py").read())
from aquakin.plant import n2o as nn
from aquakin.plant.phase_switches import split_if_resolved, switches_in
p=Plant("p",time_unit="d"); p.add_unit(mk("r")); fd(p,"r.in")
R=ev(p,p.solve((0,2.),t_eval=jnp.linspace(0,2,3),balance=True,rtol=1e-8)).carbon.direct_n2o
def spaced(plant,sol,rate):   # the same estimate with the points repeated at a switch counted once
    t=np.asarray(sol.t_native,float); y=np.asarray(rate,float); ph=np.searchsorted(switches_in(plant,t[0],t[-1]),t,side="right"); d=0.
    for q in np.unique(ph):
        at=np.flatnonzero(ph==q); at=at[np.r_[True,np.diff(t[at])>1e-7*(t[-1]-t[0])]]; f=np.trapezoid(y[at],t[at]); h=np.unique(np.append(at[::2],at[-1])); c=np.trapezoid(y[h],t[h]) if h.size<at.size else 0.; d+=abs(f-c)
    return d/np.trapezoid(np.abs(y),t)
for n in (21,41,81,161,321,33,97):
    s=p.solve((0,2.),t_eval=jnp.linspace(0,2,n)); ln(f"linspace(0, 2, {n}) every {2880/(n-1):.0f} min",ev(p,s),R)
    q,_=split_if_resolved(p,s); r=sum(nn._stripped_rates(p,q,q.params,["r"],"SN2O").values()); print("    share now",round(nn._rests_on_spacing(p,q,r),4),"with repeated points counted once",round(spaced(p,q,r),4))
    if n==41: t=np.asarray(q.t_native); print("    points of the air phase, d:",[f"{x:.10f}" for x in t[(t>.0499)&(t<.1501)]],"rate",np.round(np.asarray(r)[(t>.0499)&(t<.1501)]))
