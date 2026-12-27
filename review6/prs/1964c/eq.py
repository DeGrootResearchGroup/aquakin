"""Everything read from a compiled plant against the live one: evaluate with limits and loads, sludge metrics, balance, streams, digester; day, hour, and a model in smaller units."""
import warnings; warnings.simplefilter("ignore")
import sys,os,dataclasses,aquakin,numpy as np,jax.numpy as jnp
from aquakin.plant import *
sys.path.insert(0,os.path.dirname(os.path.dirname(aquakin.__file__)))
from tests.model_variants import *; from tests import model_variants as MV
print(aquakin.__file__); a=aquakin.load_model("asm1"); ad=aquakin.load_model("adm1")
def flat(x,path="",out=None):
    out={} if out is None else out
    if dataclasses.is_dataclass(x) and not isinstance(x,type): x={f.name:getattr(x,f.name) for f in dataclasses.fields(x)}
    if isinstance(x,dict): [flat(v,f"{path}.{k}",out) for k,v in x.items()]
    elif isinstance(x,(list,tuple)): [flat(v,f"{path}[{i}]",out) for i,v in enumerate(x)]
    elif isinstance(x,(int,float,str,bool,type(None),np.generic)): out[path]=repr(x)
    elif hasattr(x,"shape"): out[path]=np.asarray(x).tobytes()
    elif not callable(x) and type(x).__name__ not in ("Plant","CompiledPlant","CompiledModel"): 
        try: flat(dict(vars(x)),path,out)
        except TypeError: pass
    return out
def works(m,clock,sc=1.):
    k={"d":1.,"h":24.}[clock]; P=Plant("w",time_unit=clock)
    P.add_unit(CSTRUnit("an",m,1000.,["in","ras"],conditions={"T":288.15})); P.add_unit(CSTRUnit("ae",m,2000.,["in"],conditions={"T":288.15},aeration=Aeration(kla=120./k,do_sat=8.*sc))); P.add_unit(IdealClarifier("cl",m,underflow_Q=6000./k)); P.add_unit(SetpointSplitter("s",m,{"waste":120./k},remainder_port="ras")); P.add_unit(StorageTank("eq",m,300.,output_flow=8000./k)); 
    P.connect("eq.out","an.in"); P.connect("an","ae"); P.connect("ae","cl"); P.connect("cl.underflow","s"); P.connect("s.ras","an.ras")
    f=dict(SI=30.,SS=60.,XS=150.,XI=40.,SNH=30.,SALK=7.,XB_H=30.); u=lambda n:sc if n!="SALK" else (MVS(m)); P.add_influent("feed",InfluentSeries.constant(m,Q=8000./k,**{n:v*u(n) for n,v in f.items()}),to="eq.in"); P.register_stream("effluent","cl.overflow"); P.register_stream("wastage","s.waste"); return P
def MVS(m): 
    from aquakin.utils.units import conversion_factor; return conversion_factor("mol/m3",m.species_units["SALK"])
def dig(clock):
    k={"d":1.,"h":24.}[clock]; P=Plant("d",time_unit=clock); P.add_unit(StorageTank("st",ad,160.,output_flow=170./k)); P.add_unit(ADM1DigesterUnit("dig",ad,volume=1000.)); P.connect("st.out","dig"); fd={s:float(v) for s,v in zip(ad.species,ad.default_concentrations()) if not s.startswith("S_gas")}; fd["X_c"]=20.
    P.add_influent("f",InfluentSeries.constant(ad,Q=170./k,**fd),to="st.in"); P.register_stream("effluent","dig.effluent"); return P
def cmp(l,x,y):
    A,B=flat(x),flat(y); bad=[k for k in set(A)|set(B) if A.get(k)!=B.get(k)]; print(f"   {l:26s} {len(A)} values, differ {len(bad)} {bad[:4]}",flush=True)
from aquakin.schema.loader import shipped_model_data
D=shipped_model_data("asm1"); mg=MV.compiled(MV.with_amounts_in_smaller_units(D))
for lab,mk,c in (("asm1 d",lambda:works(a,"d"),"d"),("asm1 h",lambda:works(a,"h"),"h"),("asm1 in mg/m3, h",lambda:works(mg,"h",1000.),"h"),("adm1 h",lambda:dig("h"),"h")):
    print(lab); P=mk(); C=P.compile(); T=.5*(24 if c=="h" else 1); te=jnp.linspace(0,T,9); s=P.solve((0.,T),t_eval=te); z=C.solve((0.,T),t_eval=te); print("   states",np.array_equal(s.state,z.state))
    L=[Limit("effluent","TSS",30.),Limit("effluent","COD",125.)] if "adm" not in lab else []
    for n,f in (("evaluate",lambda p,q:p.evaluate(q,settings=EvaluationSettings(indices=True),**({"limits":L} if L else {}))),("evaluate limits",lambda p,q:p.evaluate(q,settings=EvaluationSettings(limits=L)) ),("sludge_metrics",lambda p,q:sludge_metrics(p,q)),("sludge_age",lambda p,q:p.sludge_age(q)),("mass_balance",lambda p,q:p.mass_balance(q)),("effluent reading",lambda p,q:[p.stream(q,"effluent").reading(x) for x in ("TSS","COD")]),("load",lambda p,q:p.stream(q,"effluent").load("COD")),("digester_gas",lambda p,q:p.digester_gas(q)),("check",lambda p,q:p.check()),("steady_state",lambda p,q:np.asarray(p.steady_state().state)),("by hand on the other's solution",lambda p,q:p.evaluate(s))):
        r=[]
        for p,q in ((P,s),(C,z)):
            try: r.append(f(p,q))
            except Exception as e: r.append(f"{type(e).__name__}: {str(e)[:110]}")
        if isinstance(r[0],str) or isinstance(r[1],str): print(f"   {n:26s}",("same: "+r[0]) if r[0]==r[1] else r,flush=True)
        else: cmp(n,*r)
