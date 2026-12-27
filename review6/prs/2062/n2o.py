import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp, dataclasses, tempfile, json, time, sys
from aquakin.plant import *
from aquakin.plant.performance import evaluate_plant, EvaluationSettings
from aquakin.plant.cost import CostFactors
from aquakin import PlantSolution
print(aquakin.__file__); OLD="n2obase" in aquakin.__file__
mm=aquakin.load_model("asm3_2step_n2o"); mn=aquakin.load_model("asmn_n2o"); a1=aquakin.load_model("asm1"); Cc={"T":293.15,"pH":7.2}
def feed(m,n2o=.5):
    c={k:v for k,v in dict(SS=60.,XS=60.,XI=30.,SNH=30.,SNH4=30.,SALK=9.,SN2O=n2o,XH=300.,XB_H=300.,XAOB=60.,XNOB=20.,XB_AOB=60.,XB_NOB=20.,SNO2=3.).items() if k in m.species_index}; return c
def ox(m): return "SO" if "SO" in m.species_index else "SO2"
def cond(m): 
    n=dict(Cc); 
    if m.name in("asm1",): n.pop("pH")
    return n
def tr(n,f):
    try: r=f()
    except Exception as e: r=f"{type(e).__name__}: {str(e)[:240]}"
    if r is not None: print(n,"|",r,flush=True)
    return r
def tz(f,t): return np.trapezoid(f,t)/(t[-1]-t[0])
def one(u,m,clock="d",Q=1000.,port="in",osc=.3,T=1.,feedkw={}):
    p=Plant("p",time_unit=clock); p.add_unit(u); tt=np.linspace(0,3,301); C=np.tile(np.asarray(m.concentrations(feed(m,**feedkw),base="zero")),(301,1)); p.add_influent("f",InfluentSeries(t=jnp.asarray(tt),Q=jnp.asarray(Q*(1+osc*np.sin(2*np.pi*tt))),C=jnp.asarray(C),model=m),to=f"{u.name}.{port}"); return p
def show(tag,p,kla,V,ratio=1.,sat=0.,name="r",T=1.,n=201,te=None,window=None,sp="SN2O",g=1.,k=1.,**kw):
    def f():
        t=np.linspace(0,T*k,n) if te is None else te; s=p.solve((0,T*k),t_eval=jnp.asarray(t)); ev=evaluate_plant(p,s,settings=EvaluationSettings(grid_factor=.4,window=window,**kw)); cf=ev.carbon
        d=np.linspace(*(window or (0,T*k)),4001); ds=p.solve((0,T*k),t_eval=jnp.asarray(d),rtol=1e-8); C=np.asarray(ds.C_named(name,sp)); st=np.asarray(ds.unit_state(name)); v=V(st) if callable(V) else V; kk=kla(d,ds) if callable(kla) else kla
        R=tz(ratio*kk*(C-sat)*v,d)*g*k/1000; got=None if cf is None else cf.direct_n2o; en=ev.energy.get("total",0)*.4; tot=en+R*44/28*273
        return f"direct {got} RIGHT {R:.6g} "+("ok " if got is not None and abs(got-R)<2e-3*abs(R)+1e-12 else "<<< ")+(f"total {cf.total_co2e:.5f} RIGHT {tot:.5f} reason {getattr(cf,'n2o_reason','-')!r}" if cf else "no carbon")+f" notes {[x for x in ev.notes if 'arbon' in x or 'N2O' in x]}"
    return tr(tag,f)
