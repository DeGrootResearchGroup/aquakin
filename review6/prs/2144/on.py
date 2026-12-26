"""reuse_jacobian=True: gradients by every route against central differences of tight default solves. usage: on.py <case,...>"""
import sys,time,warnings; warnings.simplefilter("ignore"); sys.path.insert(0,"../2123")
import aquakin,jax,jax.numpy as jnp,numpy as np
from aquakin import *
import battery as Q
print(aquakin.__file__); D=DifferentiationConfig; I=IntegratorConfig; ON=I(reuse_jacobian=True); FW=D(mode="forward",method="through_solve"); TH=D(method="through_solve")
def report(n,want,got,scale=None):
    want,got=np.asarray(want,float),np.asarray(got,float); s=np.abs(want).max(); print(f"   {n:34s} worst diff / largest {np.nanmax(np.abs(got-want))/s:.2e}  GOT {np.round(got.ravel()[:3],6)} RIGHT {np.round(want.ravel()[:3],6)}{' NAN' if np.isnan(got).any() else ''}",flush=True)
def fd(f,v,ix,h=1e-3): return np.array([(float(f(v.at[i].multiply(1+h)))-float(f(v.at[i].multiply(1-h))))/2/h for i in ix])
def run(n,f):
    t=time.time()
    try: r=f(); print(f"      {time.time()-t:.0f}s",end=""); return r
    except Exception as e: print("   RAISED",n,type(e).__name__,str(e)[:300].replace("\n"," "),flush=True)
def plantcase(n,p,T,u,s,names,rtol=1e-6,ev=None,y0=None):
    print("==",n,flush=True); v0=p.default_parameters(); p.initial_state(); j=p._state_layout[u][0]+p.units[u].model.species_index[s]; ix=[p.parameter_index(k) for k in names]; kw=dict(events=ev) if ev else {}; kw|=dict(y0=y0) if y0 is not None else {}
    f=lambda v,i=I(),d=D(),r=rtol:p.solve((0,T),jnp.asarray([T]),params=v,rtol=r,integrator=i,diff=d,**kw).state[-1,j]
    w=run("fd",lambda:fd(lambda v:f(v,r=1e-9),v0,ix)); vi=np.asarray(v0)[ix]
    for l,i,d,g in [("off stable",I(),D(),jax.grad),("ON stable",ON,D(),jax.grad),("ON through solve",ON,TH,jax.grad),("ON forward",ON,FW,jax.jacfwd),("ON stable dense",I(reuse_jacobian=True,colored_jacobian=False),D(),jax.grad)]:
        if ev and l=="ON stable dense": continue
        q=run(l,lambda:np.asarray((g if g is jax.grad else (lambda h:lambda v:jnp.stack([jax.jvp(h,(v,),(jnp.zeros_like(v).at[k].set(1.),))[1] for k in ix])))(lambda v:f(v,i,d))(v0)))
        if q is not None: report(l,w,(q[ix] if g is jax.grad else q)*vi)
    return f,v0,ix,w
P=["asm1.muA","asm1.muH","asm1.kh"]
def dyn():
    p,T,u,s,_=Q.C["several"](); T=8.5; plantcase("late feed and kLa ramps, 52 states",p,T,u,s,P)
    out=lambda z:z.C_named(u,s); k=dict(output_fn=out,t_span=(0,T),t_eval=jnp.array([7.,T]),wrt=P,rtol=1e-6)
    tight=run("ds tight",lambda:p.dynamic_sensitivity(mode="forward",**{**k,"rtol":1e-9}))
    for l,m in (("dynamic_sensitivity ON reverse","reverse"),("dynamic_sensitivity ON forward","forward")):
        q=run(l,lambda:p.dynamic_sensitivity(mode=m,integrator=ON,**k)); 
        if q is not None: report(l,tight,q)
def pulse():
    p,T,u,s,_=Q.C["day_pulse"](); plantcase("one-day pulse by step()",p,8.3,u,s,P)
def events():
    p=Q.line(Q.ser([0,60]),n=2); p.initial_state(); j=p._state_layout["t0"][0]+Q.a.species_index["SS"]
    plantcase("two tanks, a slug at t=3",p,4.,"t1","SNH",P,ev=[Event(at_times=[3.],apply=lambda t,y,q:y.at[j].add(80.),name="slug")])
def small():
    p=Q.line(Q.ser([0,2,2.5,60],Q=[1000,1000,2000,2000]),n=1); plantcase("one tank, 13 states, late flow ramp",p,3.5,"t0","SNH",P)
def react():
    m=aquakin.load_model("asm1"); C0=m.concentrations({"SO":2.,"SNH":20.,"SS":60.,"XB_H":2000.,"XB_A":100.,"XS":100.,"SALK":7.}); co=m.default_conditions(); p0=m.default_parameters(); nm=["muA","muH","kh"]; ix=[m.param_index[k] if k in m.param_index else [i for a,i in m.param_index.items() if a.endswith(k)][0] for k in nm]; j=m.species_index["SNH"]
    B=lambda i=I(),r=1e-6,d=D():BatchReactor(m,co,settings=SolverSettings(rtol=r,integrator=i,diff=d))
    for T in (.3,):
        f=lambda v,i=I(),r=1e-6,d=D():B(i,r,d).solve(C0,(0,T),jnp.array([T]),params=v).C[-1,j]
        w=fd(lambda v:f(v,r=1e-10),p0,ix); vi=np.asarray(p0)[ix]; print("== batch asm1")
        for l,i,d in [("off stable",I(),D()),("ON stable",ON,D()),("ON through",ON,TH)]: report(l,w,np.asarray(jax.grad(lambda v:f(v,i,d=d))(p0))[ix]*vi)
        report("ON forward",w,np.asarray(jax.jacfwd(lambda v:f(v,ON,d=FW))(p0))[ix]*vi)
        S=jnp.array([.8,1.,1.25]); vm=jax.vmap(lambda s:f(p0*s,ON))(S); al=np.array([float(f(p0*s,ON)) for s in S]); report("vmap value vs alone",al,vm)
        gv=jax.vmap(jax.grad(lambda v:f(v,ON)))(jnp.stack([p0*s for s in S])); ga=np.stack([jax.grad(lambda v:f(v,ON))(p0*s) for s in S]); report("vmap grad vs alone",ga,gv)
        def at(v,i=ON,r=1e-6): return B(i,r).solve(C0,(0,T),jnp.array([T]),params=v,events=[Event(at_times=[.1],apply=lambda t,C,q:C.at[1].add(60.))]).C[-1,j]
        we=run("ev fd",lambda:fd(lambda v:at(v,I(),1e-10),p0,ix)); q=run("ev",lambda:np.asarray(jax.grad(at)(p0))[ix]*vi); 
        if q is not None: report("ON, two events (time and state)",we,q)
def reactors():
    s=aquakin.load_model_from_file('/tmp/claude-0/s/258095737608/scratchpad/pr/main6/tests/fixtures/simple_model.yaml'); U=SpatialConditions.uniform(1,T=293.15); y=jnp.array([1.,0.]); K=s.param_index["A_to_B.k"]; p0=s.default_parameters()
    for l,mk in [("dispersed",lambda i,r,d:DispersedFlowReactor(s,U,AxialGeometry(length=30.,n_cells=30),velocity=.5,dispersion_number=.05,settings=SolverSettings(rtol=r,integrator=i,diff=d))),("tanks",lambda i,r,d:TanksInSeries(s,U,30,20.,settings=SolverSettings(rtol=r,integrator=i,diff=d)))]:
        f=lambda v,i=I(),r=1e-6,d=D():(lambda R:R.solve(y,(0,25.),jnp.array([25.]),params=v if len(v)==len(R.parameter_model.default_parameters()) else v,inlet={"A":1.}).profile.reshape(-1)[-4:].sum())(mk(i,r,d))
        v=mk(I(),1e-6,D()).parameter_model.default_parameters() if hasattr(mk(I(),1e-6,D()),"parameter_model") else p0; ix=list(range(len(v))); w=run(l,lambda:fd(lambda q:f(q,r=1e-10),v,ix)); print("==",l,len(v))
        for a,i,d in [("off stable",I(),D()),("ON stable",ON,D()),("ON through",ON,TH)]:
            q=run(a,lambda:np.asarray(jax.grad(lambda q:f(q,i,d=d))(v))*np.asarray(v)); 
            if q is not None: report(l+" "+a,w,q)
for c in sys.argv[1].split(","): globals()[c]()
