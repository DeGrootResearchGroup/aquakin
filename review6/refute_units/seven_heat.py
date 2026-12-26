"""Finding 7: feed a conservative tracer A = T_feed-200 stepped with the temperature: same water, same mixing, so in the tank and on the bypass
T must equal A+200 once started equal. Then the heat closure of the whole tank, in = out + d(VT)."""
import sys; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/units")
from common import *
from aquakin.plant import HeatBalanceTemperature
m=tiny(0.,0.)
def run(name,Qin,Qout,frac,**k):
    p=Plant("p",time_unit="d"); p.set_temperature_model(HeatBalanceTemperature()) if hasattr(p,"set_temperature_model") else None
    C0=np.asarray(m.default_concentrations()).copy(); C0[0]=88.15
    p.add_unit(StorageTank("st",m,volume=1000.,output_flow=Qout,initial_fraction=frac,initial_concentrations=jnp.asarray(C0),**k))
    p.add_influent("in",InfluentExpression(m,Q=Qin,composition={"A":"88.15+10*step(t-1)"},T="288.15+10*step(t-1)"),to="st.in")
    t=jnp.linspace(0,3,12001); s=p.solve((0.,3.),t_eval=t); o=p.stream(s,"st.out"); b=p.stream(s,"st.bypass")
    for h in(.05,.2,.5,1.):
        i=int((1+h)*4000); print(name,f"{h} d after step: V {float(np.asarray(s.state)[i,5]):.0f} T out {float(o.T[i]):.2f} tracer says {float(o.C[i,0])+200:.2f} | bypass Q {float(b.Q[i]):.0f} T {float(b.T[i]):.2f} tracer says {float(b.C[i,0])+200:.2f}")
run("default half full, in=out",500.,500.,.5)
run("near empty",1000.,2000.,.12)
run("full, bypassing",2000.,100.,.95)
