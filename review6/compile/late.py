"""Later corners: a parameter that makes a loop's feed vary after a first constant solve; first compile inside jit on an hourly plant;
expression constants edited; solve options; calibration and Fisher information on a compiled plant; plants without a clock."""
import warnings; warnings.simplefilter("ignore")
import sys; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/units")
from common import tiny, np, jnp, jax, aquakin
from aquakin.plant import *
from aquakin.plant.influent import InfluentSeries, InfluentExpression
import dataclasses, inspect
M=tiny()
def tank(n,V,**k): return CSTRUnit(name=n,model=M,volume=V,input_port_names=["in"],conditions={"T":293.15},**k)
def build(amp=0.,Qp=300.,V=100.,clock="d",bio=1.):
    F={"d":1.,"h":24.}[clock]
    p=Plant("p",time_unit=clock)
    p.add_unit(MixerUnit("mix",["f1","f2","rec"],M)); p.add_unit(SetpointSplitter("sp",M,{"rec":Qp/F},"out")); p.add_unit(tank("a",V))
    p.connect("mix","sp"); p.connect("sp.rec","mix.rec"); p.connect("sp.out","a")
    p.add_influent("f1",InfluentExpression(M,Q="10*(1+amp*sin(6*t))",composition={"A":"100*bio","XI":7.},T="290+amp",constants={"amp":amp,"bio":bio}),to="mix.f1")
    p.add_influent("f2",InfluentExpression(M,Q=5.,composition={"A":10.},T=283.),to="mix.f2"); p.effluent_endpoint="a.out"; return p
te=jnp.linspace(0,2.,5)
def num(p,F=1.,**k):
    s=p.solve((0.,2.*F),t_eval=te*F,**k); return np.concatenate([np.asarray(s.state).ravel()]+[np.asarray(getattr(p.stream(s,e),x)).ravel() for e in("sp.rec","a.out") for x in "CT"])
rel=lambda a,b:"shape" if a.shape!=b.shape else float(np.max(np.abs(a-b))/np.max(np.abs(a)))
def tr(n,f):
    try: r=f()
    except Exception as e:
        r=f"RAISES {type(e).__name__}: {str(e)[:250]}"
    print(n,r,flush=True)
def go():
    out=[]
    for order in("const first","vary first"):
        for comp in(False,True):
            p=build(); P=p.compile() if comp else p; q=P.parameter_values({"f1.amp":.9})
            if order=="const first": num(P)
            v=num(P,params=q); c=num(P); out.append((order,comp,rel(num(build(.9)),v),rel(num(build()),c)))
    # no-loop reference: pump ~0
    return out,"loop-free ref",rel(num(build(.9,Qp=1e-9))[:25],num(build(.9))[:25])
tr("amp by params",go)
def go():
    p=build(clock="h",amp=.5); got=[]
    @jax.jit
    def f(x): c=p.compile(); got.append(c); return c.derivative(c.initial_state()*x)[0]
    a=float(f(1.)); c=got[0]; return a,rel(num(build(.5,clock="h"),24.),num(c,24.)),rel(num(build(.5,clock="h"),24.),num(p,24.)),rel(num(build(.5)),num(c,24.)),p.compile() is c
tr("first compile in jit, hours",go)
def go():
    p=build(); c=p.compile(); b=num(c); p.influents["f1"].constants["bio"]=2.; return rel(b,num(c)),rel(num(build(bio=2.)),num(p)),rel(num(build(bio=2.)),num(p.compile())),rel(b,num(p))
tr("constant edited",go)
tr("forward_fast/balance",lambda:(rel(num(build(.5),forward_fast=True),num(build(.5).compile(),forward_fast=True)),rel(num(build(.5),balance=True),num(build(.5).compile(),balance=True))))
from aquakin.plant.calibrate import PlantObservable
print([x for x in dir(PlantObservable) if not x.startswith("_")])
def go():
    p=build(.5); c=p.compile(); tr_=p.solve((0.,2.),t_eval=te); d=np.asarray(tr_.state)[:,:1]*1.07
    from aquakin.plant import PlantObservable as O
    ob=[O("a.out",("A",))]
    r=[]
    for P in(p,c):
        k=P.calibrate(observations=d,t_obs=te,observables=ob,free_params=["tiny.r1.k"]) ; r.append(k.params if hasattr(k,"params") else k)
    p.units["a"].volume=50.
    k=c.calibrate(observations=d,t_obs=te,observables=ob,free_params=["tiny.r1.k"]); r.append(k.params if hasattr(k,"params") else k)
    k=p.calibrate(observations=d,t_obs=te,observables=ob,free_params=["tiny.r1.k"]); r.append(k.params if hasattr(k,"params") else k)
    return [np.asarray(x)[:3] for x in r]
tr("calibrate",go)
from aquakin.plant import calibrate as cc; print(inspect.signature(cc.calibrate_plant))
def go():
    p=Plant("n"); p.add_unit(tank("a",100.)); p.add_influent("f",M.influent({"A":100.},Q=10.),to="a.in"); c=p.compile(); return rel(np.asarray(p.solve((0.,1.)).state),np.asarray(c.solve((0.,1.)).state)),c.time_unit
tr("no clock",go)
