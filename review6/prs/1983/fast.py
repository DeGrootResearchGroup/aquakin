"""Plants whose chemistry is fast (seconds and below): forward_fast & solve_sensitivity vs the default solve."""
from common import *
QU=1/86400.
def tank(mod,unit,feed,tau,C0,**kw):
    m=aquakin.load_model(mod) if isinstance(mod,str) else mod
    d={"s":86400.,"min":1440.,"h":24.,"d":1.}[unit]
    P=Plant("t",time_unit=unit); P.add_unit(CSTRUnit("tank",model=m,volume=100.,input_port_names=["i"],conditions={k:float(v[0]) for k,v in m.default_conditions().fields.items()},**kw))
    P.add_influent("f",InfluentSeries.constant(m,{n:float(feed[i]) for n,i in m.species_index.items()},Q=100./(tau*QU)),to="tank.i")
    return P,jnp.asarray(C0),d/86400.
def both(n,P,y0,te,rts,wrt=2,atf=lambda r:None,T=None):
    p=P.default_parameters(); te=jnp.asarray(te); sp=(0.,float(te[-1]))
    ref=run(f"{n} ref",lambda:P.solve(sp,te,p,y0=y0,rtol=1e-10,atol=atf(1e-10),integrator=I()).state,rep=False)
    if False: ref=run(f"{n} ref2",lambda:P.solve(sp,te,p,y0=y0,rtol=1e-8,atol=atf(1e-8),integrator=I()).state,rep=False)
    k=P.parameter_names()[:wrt]
    for rt in rts:
        a=run(f"{n} default rtol{rt:g}",lambda:P.solve(sp,te,p,y0=y0,rtol=rt,atol=atf(rt),integrator=I(max_steps=100000)).state,rep=False)
        b=run(f"{n} ff rtol{rt:g}",lambda:P.solve(sp,te,p,y0=y0,rtol=rt,atol=atf(rt),forward_fast=True,integrator=I(max_steps=100000)).state)
        s=run(f"{n} S rtol{rt:g}",lambda:P.solve_sensitivity(p,k,t_span=sp,t_eval=te,y0=y0,settings=PS(rtol=rt,atol=atf(rt),max_steps=100000))[2])
        if ref is not None:
            r=lambda x: np.nan if x is None else float(np.max(np.abs(x-ref)/(np.abs(ref)+1e-9*np.max(np.abs(ref)))))
            print(f"     rel err vs ref: default {r(a):.2e} ff {r(b):.2e}",flush=True)
if __name__=="__main__":
    for mod in("ozone_bromate","uv_h2o2"):
        m=aquakin.load_model(mod); print(mod,m.time_unit if hasattr(m,"time_unit") else "",list(m.species)[:6]); C=m.default_concentrations()
        for u in("s",):
            P,y,sc=tank(m,u,C,600.,C); both(f"{mod} {u}",P,y,np.array([0.,10.,100.,1000.])*(1. if u=="s" else 1/86400.),(1e-6,1e-8,1e-10),atf=lambda r:r*1e-10)
    save("fast")
