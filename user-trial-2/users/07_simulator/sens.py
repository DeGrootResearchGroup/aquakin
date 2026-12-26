import sys; sys.argv=["x","noiss"]
from final import *
t=np.linspace(0,35,35*48+1); m=t>=7
def run(lbl, fd, ch={}):
    p0=build("a",feed_mean); p=build("b",fd)
    pr=p0.default_parameters()
    for k,v in ch.items(): pr=pr.at[p0.parameter_index("asm1."+k)].set(v)
    ss=p0.steady_state(params=pr)
    s=p.solve(t_span=(0.,35.),t_eval=jnp.asarray(t),y0=ss.state,params=pr,forward_fast=True)
    e=s.stream("effluent"); q=np.asarray(e.Q)[m]
    a=lambda y: tmean(np.asarray(y)[m]*q,t[m])/tmean(q,t[m])
    d=np.array([np.average(np.asarray(e.C_named("SNH"))[i*48:i*48+48]) for i in range(35)])
    print(lbl, ss.converged,"NH3 %.3f NO3 %.2f TKN %.2f COD %.1f TSS %.1f; max day %.2f d%d; MLSS3 %.0f WAS %.0f"%(a(e.C_named("SNH")),a(e.C_named("SNO")),a(derived_TKN(e.C,model)),a(derived_COD(e.C,model)),a(tss(e)),d.max(),d.argmax()+1,tmean(tss(s.stream("tank3.out"))[m],t[m]),tmean((tss(s.stream("wastage"))*np.asarray(s.stream("wastage").Q))[m],t[m])/1000/LB),flush=True)
run("linear between daily values", series(np.arange(35.),Q*MG,C,TC+273.15))
run("my simulator's nitrifiers (from memory)", feed, dict(muA=1.025,bA=.229,KNH_A=.7))
