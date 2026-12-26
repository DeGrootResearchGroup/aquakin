"""Water line + thickener + digester + reject recycle. Reverse-mode (default) and forward sensitivities
against central finite differences, with the translators built from the plant's own model objects and
from second loads of the same models (which connect accepts). Seeds: none / asm1 seed / adm1 seed."""
import sys, numpy as np, aquakin, jax, jax.numpy as jnp, time
from aquakin.plant import ASM1toADM1, ADM1toASM1, ADM1DigesterUnit, IdealThickener, MixerUnit
from aquakin.plant.streams import Stream
a=aquakin.load_model("asm1"); d=aquakin.load_model("adm1")
F0=dict(SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,XB_A=1.,SNH=31.56,SND=0.,XND=0.,SALK=7.,SO=0.,SNO=0.)
F1={**F0,"XND":40.,"SND":10.,"XB_H":200.,"XB_A":20.}
def infl():
    t=np.array([0,1.,1.001,30.]); C=np.array([[F.get(s,0.) for s in a.species] for F in(F0,F0,F1,F1)])
    return aquakin.InfluentSeries(t=t,Q=np.full(4,1000.),C=C,model=a,T=np.full(4,288.15))
def build(fresh=False,seed=None):
    A,D=(aquakin.load_model("asm1"),aquakin.load_model("adm1")) if fresh else (a,d)
    p=aquakin.Plant("p",time_unit="d")
    p.add_unit(MixerUnit("mix",model=a,input_port_names=["f","rej"]))
    for i in(1,2): p.add_unit(aquakin.CSTRUnit(f"t{i}",a,volume=300.,input_port_names=["in"],conditions={"T":288.15},aeration=aquakin.Aeration(kla=80.) if i==2 else None))
    p.add_unit(IdealThickener("th",a,target_tss_percent=3.0)); p.add_unit(ADM1DigesterUnit("dig",d,volume=200.))
    p.add_influent("f",infl(),to="mix.f")
    p.connect("mix","t1");p.connect("t1","t2");p.connect("t2","th")
    p.connect("th.underflow","dig",translator=ASM1toADM1(A,D))
    iv=None
    if seed=="asm1": iv=Stream(Q=jnp.asarray(5.),C=a.default_concentrations(),model=a,scalars={"T":jnp.asarray(288.15)})
    if seed=="adm1": iv=Stream(Q=jnp.asarray(5.),C=d.default_concentrations(),model=d,scalars={"T":jnp.asarray(308.15)})
    p.connect("dig","mix.rej",translator=ADM1toASM1(D,A),initial_value=iv)
    return p
if __name__=="__main__":
    T=8.
    x=build(); print("recycle",x._recycle_keys if hasattr(x,"_recycle_keys") else None)
    base=None
    for s in (None,"asm1","adm1"):
        try:
            p=build(seed=s); r=np.asarray(p.solve(t_span=(0,T),t_eval=np.array([T])).state[-1])
            if base is None: base=r
            print("seed",s,"maxrel diff",np.max(np.abs(r-base)/(np.abs(base)+1e-9)))
        except Exception as e: print("seed",s,type(e).__name__,str(e)[:300])
    print("recycle",x._recycle_keys)
    for fresh in(False,True):
        p=build(fresh); v0=p.default_parameters(); ix=p._plant_param_index()
        def f(v):
            z=p.solve(t_span=(0,T),t_eval=jnp.asarray([T]),params=v,rtol=1e-8)
            return 1000*p._split_state(z.state[-1])["dig"][d.species_index["S_IN"]]
        f(v0); g=np.asarray(jax.grad(f)(v0))
        for k in("asm1.muH","asm1.i_XB","asm1.kh","adm1.N_aa","adm1.N_I","asm1.bH"):
            i=ix[k];h=1e-3*float(v0[i]); fd=(float(f(v0.at[i].add(h)))-float(f(v0.at[i].add(-h))))/2/h
            print("fresh" if fresh else "same",k,"rev %.6g fd %.6g rel %.2g"%(g[i],fd,(g[i]-fd)/fd))
