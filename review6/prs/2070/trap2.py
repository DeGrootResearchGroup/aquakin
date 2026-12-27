"""Things that switch on from an exact zero in plants: late seed in the feed of a loop, a controller, dosing, minerals from zero. Compare trees and RIGHT."""
import sys,warnings; warnings.simplefilter("ignore")
import numpy as np, jax, jax.numpy as jnp, aquakin
from aquakin import *; from aquakin.plant import *; from scipy.integrate import solve_ivp
print(aquakin.__file__); IC=IntegratorConfig; np.set_printoptions(precision=6,linewidth=220)
O={"default":{}, "o5":dict(integrator=IC(order=5)),"ff":dict(forward_fast=True)}
def ref(P,y0,te,sw):
    f=jax.jit(lambda t,y:P.derivative(y,t=t) ) 
    J=jax.jit(jax.jacfwd(lambda y,t:P.derivative(y,t=t)))
    b=[0.]+list(sw)+[float(te[-1])]; y=np.asarray(y0); out=[]
    for a,c in zip(b,b[1:]):
        ts=[t for t in np.asarray(te) if a<=t<c or (t==c==b[-1])]; e=1e-12*(c-a)
        g=lambda t,z:np.asarray(f(min(max(t,a+e),c-e),jnp.asarray(z)))
        s=solve_ivp(g,(a,c),y,"BDF",jac=lambda t,z:np.asarray(J(jnp.asarray(z),min(max(t,a+e),c-e))),t_eval=sorted(set(ts+[c])),rtol=1e-9,atol=1e-12); y=s.y[:,-1]; out+=[s.y[:,list(s.t).index(t)] for t in ts]
    return np.array(out)
def cmp(lab,P,y0,te,sw,ix,keys=("default","o5","ff")):
    r=ref(P,y0,te,sw); print(lab,"RIGHT",r[:,ix].tolist())
    for k in keys:
        try: y=np.asarray(P.solve((0.,float(te[-1])),y0=y0,t_eval=te,rtol=1e-7,**O[k]).state); print("  ",k,"worst abs/(1e-3+|right|)",f"{(np.abs(y-r)/(1e-3+np.abs(r))).max():.2e}",y[:,ix].tolist())
        except Exception as e: print("  ",k,type(e).__name__,str(e)[:200])
a=load_model("asm1"); A=a.species_index["XB_A"]; NH=a.species_index["SNH"]
def loop(expr,ae):
    P=Plant("l",time_unit="d")
    P.add_unit(CSTRUnit("anox",a,volume=1500.,input_port_names=["in","rec","ras"],conditions={"T":293.15})); P.add_unit(CSTRUnit("aer",a,volume=2500.,input_port_names=["in"],conditions={"T":293.15},aeration=ae))
    P.add_unit(SetpointSplitter("sp",a,{"rec":3000.},remainder_port="out")); P.add_unit(IdealClarifier("cl",a,underflow_Q=1000.)); P.add_unit(SetpointSplitter("us",a,output_port_flows={"waste":150.},remainder_port="ras"))
    P.connect("anox","aer"); P.connect("aer","sp"); P.connect("sp.rec","anox.rec"); P.connect("sp.out","cl.inlet"); P.connect("cl.underflow","us.in"); P.connect("us.ras","anox.ras")
    P.add_influent("feed",InfluentExpression(a,Q=1000.,composition={"SI":30.,"SS":60.,"XS":200.,"SNH":30.,"XB_H":5.,"SALK":7.,"XB_A":expr},time_unit="d"),to="anox.in"); return P
n=a.n_species
for lab,ae in (("loop, nitrifiers in the feed from day 100",Aeration(kla=120.,do_sat=8.)),("same, DO controller",Aeration(do_setpoint=2.,do_sat=8.))):
    P=loop("0.01*step(t-100)",ae); y0=P.initial_state(); pos=P._named_positions(); ab=[int(e["XB_A"]) for e in pos.values() if "XB_A" in e]; y0=y0.at[jnp.array(ab)].set(0.)
    cmp(lab+" [XB_A SNH]",P,y0,jnp.array([0.,99.,101.,110.,130.,200.]),[100.],[int(pos["aer"]["XB_A"]),int(pos["aer"]["SNH"])],("default","o5","ff") if "DO" not in lab else ("default",))
for nm in ("precipitation_metal_phosphate_equilibrium","precipitation_struvite_calcite","precipitation_metal_phosphate"):
    m=load_model(nm); C=m.default_concentrations(); X=[i for s,i in m.species_index.items() if s.startswith("X_")]; cond=m.default_conditions()
    for z in ("minerals 0","all but first metal 0"):
        C0=C.at[jnp.array(X)].set(0.); tm={"s":3600.,"d":2.,"h":48.,"min":600.}.get(m.time_unit,1.); te=np.linspace(0,tm,4)
        if z!="minerals 0": C0=C0.at[1].set(0.)
        rf=jax.jit(lambda c:m.dCdt(c,m.default_parameters(),{k:jnp.asarray(v) for k,v in cond.fields.items()},0)); jf=jax.jit(jax.jacfwd(rf))
        s=solve_ivp(lambda t,c:np.asarray(rf(jnp.asarray(c))),(0,tm),np.asarray(C0),"BDF",jac=lambda t,c:np.asarray(jf(jnp.asarray(c))),rtol=1e-9,atol=1e-13,t_eval=te)
        print(nm,z,m.time_unit,"RIGHT",s.y[:,-1])
        for o in (3,5):
            try: y=np.asarray(BatchReactor(m,cond,settings=SolverSettings(rtol=1e-7,integrator=IC(order=o))).solve(C0,(0.,tm),jnp.asarray(te)).C); print("   order",o,"worst",f"{(np.abs(y-s.y.T)/(1e-6+np.abs(s.y.T))).max():.2e}",y[-1])
            except Exception as e: print("   order",o,type(e).__name__,str(e)[:200])
