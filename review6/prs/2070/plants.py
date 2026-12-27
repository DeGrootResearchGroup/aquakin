"""Absent organisms in whole plants. GOT max|absent|, RIGHT 0."""
import sys,warnings,time; warnings.simplefilter("ignore")
import numpy as np, jax, jax.numpy as jnp, aquakin
from aquakin import *; from aquakin.plant import *
from aquakin.plant.a2o import build_a2o; from aquakin.plant.bsm.bsm1 import build_bsm1,build_bsm1_closed_loop
print(aquakin.__file__); IC=IntegratorConfig
ALL={"default":{}, "1e-4":dict(rtol=1e-4),"o5":dict(integrator=IC(order=5)),"o5 1e-4":dict(rtol=1e-4,integrator=IC(order=5)),"dense":dict(integrator=IC(colored_jacobian=False)),"pers":dict(integrator=IC(persistent_newton=True)),"ff":dict(forward_fast=True)}
def names(P):
    d={int(np.ravel(i)[j]):f"{u}.{k}" for u,e in P._named_positions().items() for k,i in e.items() for j in range(np.size(i))}
    return [d.get(i,"?") for i in range(int(P.initial_state().shape[0]))]
def go(lab,P,sp,T,keys,ss=True,watch=None):
    # each state's name ends with .species
    nm=names(P)
    ix=np.array([i for i,n in enumerate(nm) if n.split(".")[-1].split("[")[0] in sp or any(n.endswith("."+s) for s in sp)])
    y0=P.initial_state().at[ix].set(0.); w=nm.index(watch) if watch else 0
    print(lab,"absent states",len(ix),"of",len(nm),nm[ix[0]],flush=True)
    for k in keys:
        t0=time.time()
        try: y=np.asarray(P.solve((0.,T),y0=y0,t_eval=jnp.linspace(0,T,7),**({"rtol":1e-6}|ALL[k])).state); print(f"   {k:8s} {np.abs(y[:,ix]).max():.2g}  end {nm[w]} {y[-1,w]:.8g}  {time.time()-t0:.0f}s",flush=True)
        except Exception as e: print("  ",k,type(e).__name__,str(e)[:160],flush=True)
    if ss:
        for n,f in (("ss",lambda:P.steady_state(y0=y0,fallback=False)),("rtss",lambda:P.run_to_steady_state(y0=y0))):
            try: q=f(); print(f"   {n:8s} {np.abs(np.asarray(q.state)[ix]).max():.2g} conv {bool(q.converged)} end {float(q.state[w]):.8g}",flush=True)
            except Exception as e: print("  ",n,type(e).__name__,str(e)[:160],flush=True)
def bsmfeed(P,a,to,**x):
    pass
which=sys.argv[1]
if which=="bsm1":
    a=load_model("asm1"); P=build_bsm1(a); f=dict(SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,SNH=31.56,SND=6.95,XND=10.59,SALK=7.)
    print(P.list_units() if callable(P.list_units) else ""); to=[u for u in P.units][0]
    P.add_influent("feed",a.influent(f,Q=18446.,T=288.15),to=sys.argv[2]); go("bsm1",P,["XB_A"],600.,["default","1e-4","o5","o5 1e-4","pers","ff"],watch=[n for n in names(P) if "SNH" in n][4])
if which=="cl":
    a=load_model("asm1"); P=build_bsm1_closed_loop(a); f=dict(SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,SNH=31.56,SND=6.95,XND=10.59,SALK=7.)
    P.add_influent("feed",a.influent(f,Q=18446.,T=288.15),to=sys.argv[2]); go("closed loop",P,["XB_A"],600.,["default","o5"],ss=False,watch=[n for n in names(P) if "SNH" in n][4])
if which=="a2o":
    P=build_a2o(use_takacs=False); m=load_model("asm2d")
    P.add_influent("feed",InfluentSeries.constant(m,dict(SF=60.,SA=60.,SNH4=30.,SPO4=8.,SI=30.,XI=40.,XS=160.,XH=30.,SALK=.007,XTSS=180.),Q=18446.),to=sys.argv[2])
    go("a2o PAO",P,["XPAO","XPP","XPHA"],400.,["default","o5","ff"],watch=[n for n in names(P) if "SPO4" in n][2]); go("a2o PAO+AUT",P,["XPAO","XPP","XPHA","XAUT"],400.,["o5"],ss=False)
if which=="adm1":
    m=load_model("adm1"); c={s:float(v) for s,v in zip(m.species,m.default_concentrations())}
    for ab in (["X_ac"],["X_h2","X_ac"],["X_fa","X_c4"]):
        P=Plant("d",time_unit="d"); P.add_unit(ADM1DigesterUnit("digester",m,volume=3400.,conditions={"T":308.15}))
        fd={s:(0. if s in ab else (20. if s=="X_c" else v)) for s,v in c.items() if not s.startswith("S_gas")}
        P.add_influent("feed",InfluentSeries.constant(m,fd,Q=100.),to="digester"); go("adm1 "+"+".join(ab),P,ab,1000.,["default","o5","ff"],watch=[n for n in names(P) if n.endswith("S_ac")][0])
if which=="sbr":
    a=load_model("asm1"); ph=[SBRPhase("fill",.1,feed=True),SBRPhase("react",.3,kla=240.),SBRPhase("settle",.1,settle=True),SBRPhase("decant",.1,decant=True),SBRPhase("idle",.05)]
    P=Plant("sbr",time_unit="d"); P.add_unit(SBRUnit("sbr",a,ph,full_volume=1000.,feed_flow=5000.,decant_flow=5000.,settling=InterfaceSettling(v_settle=400.,area=200.),initial_fraction=.5,conditions={"T":293.15},feed="storage",storage_volume=600.))
    P.add_influent("feed",a.influent(dict(SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,SNH=31.56,SALK=7.),Q=769.,T=293.15),to="sbr.feed"); go("sbr",P,["XB_A"],26.,["default","o5"],ss=False,watch=[n for n in names(P) if "SNH" in n][0])
if which=="ifas":
    a=load_model("asm1"); P=Plant("i",time_unit="d"); P.add_unit(IFASUnit("ifas",a,volume=1000.,input_port_names=["in"],specific_surface_area=500.,fill_fraction=.4,biofilm_thickness=4e-4,n_layers=5,conditions={"T":293.15},aeration=Aeration(kla=100.,do_sat=8.)))
    P.add_influent("feed",a.influent(dict(SI=30.,SS=60.,XS=100.,XB_H=5.,SNH=30.,SALK=7.),Q=1000.),to="ifas.in"); go("ifas",P,["XB_A"],300.,["default","o5","ff"],watch=[n for n in names(P) if "SNH" in n][0])
