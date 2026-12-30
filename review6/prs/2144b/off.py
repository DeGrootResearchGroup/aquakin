"""Option left off: states, step counts, gradients, steady states of two trees, saved for a bitwise comparison. usage: off.py <tag> <group,...>"""
import sys,time,warnings,os
warnings.simplefilter("ignore")
import diffrax,jax,jax.numpy as jnp,numpy as np
STEPS=[]; _d=diffrax.diffeqsolve
def dq(*a,**k):
    s=_d(*a,**k)
    try: jax.debug.callback(lambda n,r:STEPS.append((int(np.sum(n)),int(np.sum(r)))),s.stats["num_steps"],s.stats["num_rejected_steps"])
    except Exception: pass
    return s
diffrax.diffeqsolve=dq
import aquakin
from aquakin import *
sys.path.insert(0,"../2123")
tag=sys.argv[1]; G=sys.argv[2].split(","); print(aquakin.__file__); out={}
FX='/tmp/claude-0/s/258095737608/scratchpad/pr/p2144/tests/fixtures/'
def rec(n,f):
    t=time.time(); STEPS.clear()
    try:
        v=np.asarray(f()); jax.effects_barrier(); out[n]=v; out[n+"/steps"]=np.array(sorted(STEPS)); print(f"{n:42s} {float(np.nansum(np.abs(v))):.10g} steps {sorted(STEPS)[-2:]} {time.time()-t:.1f}s",flush=True)
    except Exception as e: out[n]=np.array(type(e).__name__+str(e)[:80]); print(n,"RAISED",type(e).__name__,str(e)[:160].replace("\n"," "),flush=True)
D=DifferentiationConfig; I=IntegratorConfig
if "react" in G:
    m=aquakin.load_model("asm1"); C0=m.concentrations({"SO":2.,"SNH":20.,"SS":60.,"XB_H":2000.,"XB_A":100.,"XS":100.,"SALK":7.}); co=m.default_conditions(); te=jnp.linspace(0,.5,7); p0=m.default_parameters(); 
    B=lambda i=I(),r=1e-6,d=D():BatchReactor(m,co,settings=SolverSettings(rtol=r,integrator=i,diff=d))
    for n,i in [("o3",I()),("o5",I(order=5)),("persist",I(persistent_newton=True)),("dtmax",I(dtmax=.01)),("persist5",I(order=5,persistent_newton=True))]:
        rec("batch "+n,lambda:B(i).solve(C0,(0,.5),te).C)
    for n,d,g in [("stable",D(),jax.grad),("through",D(method="through_solve"),jax.grad),("fwd",D(mode="forward",method="through_solve"),jax.jacfwd),("lowmem",D(adjoint_low_memory=True),jax.grad)]:
        rec("batch grad "+n,lambda:g(lambda p:B(d=d).solve(C0,(0,.5),te,params=p).C[-1].sum())(p0))
    ev=[Event(at_times=[.1],apply=lambda t,C,p:C.at[1].add(60.)),Event(cond_fn=lambda t,C,p:C[m.species_index["SO"]]-.1,direction=-1,terminal=True)]
    rec("batch events",lambda:B().solve(C0,(0,.5),te,events=ev).C)
    rec("batch vmap",lambda:jax.vmap(lambda s:B().solve(C0,(0,.2),jnp.array([.2]),params=p0*s).C)(jnp.array([.9,1.,1.1])))
    s=aquakin.load_model_from_file(FX+"simple_model.yaml"); sc=s.default_conditions(); y=jnp.array([1.,0.])
    rec("plug flow",lambda:PlugFlowReactor(s,SpatialConditions.uniform(21,T=293.15),21,10.,.5).solve(y).C)
    df=DispersedFlowReactor(s,SpatialConditions.uniform(1,T=293.15),AxialGeometry(length=30.,n_cells=20),velocity=.5,dispersion_number=.05); rec("dispersed",lambda:df.solve(y,(0,60.),jnp.linspace(0,60,5),inlet={"A":1.}).profile); rec("dispersed steady",lambda:df.steady_state({"A":2.}).profile)
    tk=TanksInSeries(s,SpatialConditions.uniform(1,T=293.15),30,20.); rec("tanks",lambda:tk.solve(y,(0,15.),inlet={"A":1.}).profile); rec("tanks steady",lambda:tk.steady_state({"A":2.}).profile)
    tk=TanksInSeries(s,SpatialConditions.uniform(1,T=293.15),30,20.,settings=SolverSettings(integrator=I(persistent_newton=True))); rec("tanks persist",lambda:tk.solve(y,(0,15.),inlet={"A":1.}).profile)
    bf=BiofilmReactor(m,co,n_layers=6,thickness=8e-4,area_per_volume=50.,diffusivity=1e-4,boundary_layer=1e-4,fixed_mask=jnp.array([q=="XI" for q in m.species])); rec("biofilm",lambda:bf.solve(C0,(0,.05),jnp.array([0,.05])).C)
    rec("sens",lambda:B().solve_sensitivity(C0,(0,.2),jnp.array([.2]),params=p0,sens_params=["muH","KS"] if "muH" in m.param_index else list(m.param_index)[:2])[1])
def plant_group(tagp,p,T,y0,p0,cols=("auto",),grads=True,order5=True):
    te=jnp.linspace(0,T,5); kw={} if y0 is None else dict(y0=y0); sm=lambda z:(z.state[-1]/(1+jnp.abs(z.state[-1]))).sum()
    for c in cols:
        rec(f"{tagp} solve col={c}",lambda:p.solve((0,T),te,params=p0,integrator=I(colored_jacobian=c),**kw).state)
        rec(f"{tagp} solve again col={c}",lambda:p.solve((0,T),te,params=p0*1.01,integrator=I(colored_jacobian=c),**kw).state)
    if order5: rec(tagp+" order5",lambda:p.solve((0,T),te,params=p0,integrator=I(order=5),**kw).state)
    rec(tagp+" persist",lambda:p.solve((0,T),te,params=p0,integrator=I(persistent_newton=True),**kw).state)
    t=time.time(); 
    for _ in range(3): np.asarray(p.solve((0,T),te,params=p0,integrator=I(persistent_newton=True),**kw).state)
    print("   persist repeated solve",round((time.time()-t)/3,3),"s"); t=time.time()
    for _ in range(3): np.asarray(p.solve((0,T),te,params=p0,**kw).state)
    print("   default repeated solve",round((time.time()-t)/3,3),"s",flush=True)
    if grads:
        for n,d,g in [("stable",D(),jax.grad),("through",D(method="through_solve"),jax.grad)]+([("fwd",D(mode="forward",method="through_solve"),jax.jacfwd)] if grads=="all" else []):
            rec(f"{tagp} grad {n}",lambda:g(lambda v:sm(p.solve((0,T),te,params=v,diff=d,**kw)))(p0))
if "small" in G or "four" in G or "sbr" in G:
    import battery as Q
if "small" in G:
    p=Q.line(Q.ser([0,.2,.3,60],Q=[1000,1000,2000,2000]),n=2); plant_group("2 tanks",p,.6,None,p.default_parameters(),(True,False),"all"); rec("2 tanks steady",lambda:p.run_to_steady_state().state)
if "four" in G:
    p=Q.line(Q.ser([0,.2,.3,60],Q=[1000,1000,2000,2000]),n=4); plant_group("4 tanks",p,.6,None,p.default_parameters(),("auto",True,False)); rec("4 tanks steady",lambda:p.run_to_steady_state().state)
if "sbr" in G:
    from aquakin.plant import *
    p=Plant("p",time_unit="d"); ph=[SBRPhase("fill",.1,feed=True),SBRPhase("react",.25,kla=150.),SBRPhase("settle",.05,settle=True),SBRPhase("decant",.1,decant=True)]
    p.add_unit(SBRUnit("sbr",Q.a,ph,full_volume=1000.,feed_flow=2500.,decant_flow=2500.,settling=InterfaceSettling(v_settle=400.,area=200.),conditions={"T":293.15},feed="storage",storage_volume=1500.)); p.add_influent("f",Q.ser([0,60],Q=[400,400]),to="sbr.feed")
    plant_group("sbr",p,.7,None,p.default_parameters(),("auto",),False)
if "bsm1" in G or "bsm1t" in G:
    from aquakin.plant.bsm import build_bsm1,bsm1_warm_start; from aquakin.plant.influent import load_bsm1_influent
    a=aquakin.load_model("asm1")
    for g,tak in (("bsm1",False),("bsm1t",True)):
        if g in G:
            p=build_bsm1(a,use_takacs=tak); p.add_influent("feed",load_bsm1_influent("dry",a)); y0=bsm1_warm_start(p,a); plant_group(g,p,1.,y0,p.default_parameters(),("auto",False) if not tak else ("auto",),True,not tak)
            if not tak: rec(g+" steady",lambda:p.run_to_steady_state(y0=y0).state)
np.savez(f"off_{tag}_{sys.argv[2].replace(',','_')}.npz",**out)
