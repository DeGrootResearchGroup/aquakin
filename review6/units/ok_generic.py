"""Water and per-species balances by hand (dense grid, conserving model with X->A->B off or on) for single units under stepped, sinusoidal flow and T."""
from common import *
TT=3.0
def run(mk,k=(0.,0.),st=None,note=""):
    m=tiny(*k); u=mk(m); p=Plant("p",time_unit="d"); p.add_unit(u)
    Qe="1000*(1+0.5*sin(2*pi*t))+800*step(t-1)-1300*step(t-2)"
    p.add_influent("in",InfluentExpression(m,Q=Qe,composition={"A":"100+50*sin(4*pi*t)","X":"200+100*step(t-1.5)","SI":"30*step(t-0.5)","XI":"30*step(t-0.5)"}),to=f"{u.name}.{u.input_ports[0]}")
    g=np.unique(np.concatenate([np.linspace(0,TT,12001)]+[[x-1e-10] for x in(.5,1,1.5,2)]))
    s=p.solve((0.,TT),t_eval=jnp.asarray(g),rtol=1e-8,atol=1e-8)
    t=g; Q=np.maximum(1000*(1+.5*np.sin(2*np.pi*t))+800.*(t>=1)-1300.*(t>=2),0)
    C=np.stack([100+50*np.sin(4*np.pi*t),0*t,200+100.*(t>=1.5),30.*(t>=.5),30.*(t>=.5)],1)
    outs=[p.stream(s,f"{u.name}.{q}") for q in u.output_ports]
    y=np.asarray(s.state); lay=u.state_layout()
    dq=np.abs(Q-sum(np.asarray(o.Q) for o in outs)).max()
    params=None
    def inv(r):
        r=jnp.asarray(r); 
        if isinstance(u,TakacsClarifier):
            v=u.volume/u.n_layers; pb=u._part_block_size; o=np.zeros(5)
            if u.composition_mode=="per_species": o[[2,3]]=np.asarray(r[:pb]).reshape(-1,2).sum(0)*v
            else: o[2]=np.nan;
            if u.soluble_holdup: o[[0,1,4]]=np.asarray(r[pb:]).reshape(-1,3).sum(0)*v
            else: o[[0,1,4]]=0
            return o
        c=np.asarray(r[:5])
        if type(u).__name__=="HydraulicDelayUnit": return c*u.tau
        if type(u).__name__=="StorageTank": return c*float(r[5])
        return c*u.volume if len(r) else np.zeros(5)
    h=inv(y[-1])-inv(y[0]) 
    a=np.trapezoid(Q[:,None]*C,t,axis=0); b=sum(np.trapezoid(np.asarray(o.Q)[:,None]*np.asarray(o.C),t,axis=0) for o in outs)
    r=(a-b-h); 
    tot=np.array([r[[0,1,2]].sum(),r[3],r[4]])/np.array([a[:3].sum(),a[3],a[4]])
    if isinstance(u,TakacsClarifier) and u.composition_mode=="lumped_tss":
        w=.75; r1=w*(a-b)[[2,3]].sum()-(y[-1][:u.n_layers].sum()-y[0][:u.n_layers].sum())*u.volume/u.n_layers; tot=np.array([r1/(w*a[2:4].sum()),np.nan,tot[2]])
    print(type(u).__name__,note,"max |Qin-Qout|",f"{dq:.2e}","GOT rel closure [A+B+X, XI, SI]",tot)
c={"T":293.15}
tk=dict(area=250.,height=4.,particulate_species=["X","XI"],tss_factors={"X":.75,"XI":.75})
for ifx in("godunov","takacs"):
  for cm in("per_species","lumped_tss"):
    run(lambda m:TakacsClarifier("u",m,underflow_Q="300+200*step(t-1.2)",soluble_holdup=True,interface_flux=ifx,composition_mode=cm,**tk),note=ifx+cm)
run(lambda m:TakacsClarifier("u",m,underflow_Q=0.,soluble_holdup=True,**tk),note="zero underflow")
run(lambda m:TakacsClarifier("u",m,overflow_Q=700.,soluble_holdup=True,**tk),note="overflow_Q, feed goes below")
run(lambda m:PrimaryClarifier("u",m,volume=100.,settling_species=("X","XI"),t_m=.1,initial_flow=1000.,f_PS="0.01+0.01*step(t-1)"))
run(lambda m:MBRUnit("u",m,volume=200.,conditions=c,waste_flow=600.,rejection=.98),(3.,1.),note="waste above feed at times")
run(lambda m:IdealClarifier("u",m,overflow_Q="900*step(t-1)",particulate_species=["X","XI"]),note="shut overflow")
run(lambda m:IdealThickener("u",m,target_tss_percent=3.,settling_species=("X","XI"),tss_species=("X","XI")))
run(lambda m:ap.HydraulicDelayUnit("u",m,tau=.05,initial_flow=1000.),note="(outflow lags: |dQ|>0 by design)")
run(lambda m:StorageTank("u",m,volume=400.,level_setpoint=200.,level_gain=20.,output_flow_bias=1000.,output_flow_max=1500.))
run(lambda m:StorageTank("u",m,volume=400.,output_flow=1100.,empty_fraction=.1),note="empties/refills/overflows")
