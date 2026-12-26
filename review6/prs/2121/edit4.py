"""Assign every public attribute of every reactor kind, before and after a solve; compare with a reactor BUILT with the new value (its own model object)."""
import sys,warnings,copy,pickle,dataclasses; warnings.simplefilter("ignore")
import aquakin; print(aquakin.__file__,flush=True)
import jax,jax.numpy as jnp,numpy as np
from aquakin import *
FX='/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/simple_model.yaml'
def model():
    clear_model_cache(); return load_model_from_file(FX)
def cond(n=1,T=293.15): return SpatialConditions(fields={"T":jnp.full((n,),T)}) if n>1 else SpatialConditions.uniform(1,T=T)
C0=jnp.array([1.,.5]); TE=jnp.asarray([.5,3.])
SS=getattr(aquakin,"SolverSettings",None); AG=getattr(aquakin,"AxialGeometry",None)
kw=lambda:dict(settings=SS(rtol=1e-8,atol=1e-11)) if SS else dict(rtol=1e-8,atol=1e-11)
def mk(kind,**o):
    m=o.pop("model",None) or model(); c=o.pop("conditions",cond()); s=kw()
    if kind=="batch": return BatchReactor(m,c,**s)
    if kind=="pfr": return PlugFlowReactor(m,c,**{**dict(n_points=6,length=2.,velocity=.5),**o},**s)
    if kind in("disp","dispN"):
        g=o.pop("geometry",None) or AG(length=o.pop("length",2.),n_cells=6); d={"velocity":.5,("dispersion" if kind=="disp" else "dispersion_number"):.1}; d.update(o); return DispersedFlowReactor(m,c,g,inlet={"A":1.,"B":0.},**d,**s)
    if kind=="tis": return TanksInSeries(m,c,**{**dict(n_tanks=3,residence_time=2.),**o},inlet={"A":1.,"B":0.},**s)
    if kind=="bio": return BiofilmReactor(m,c,**{**dict(n_layers=3,thickness=.02,area_per_volume=20.,diffusivity=30.,boundary_layer=5e-3,fixed_mask=jnp.array([False,True]),packing_fraction=.7,dilution_rate=.3,feed=jnp.array([1.,0.])),**o},**s)
    if kind=="track": return ParticleTrackReactor(m,**{**dict(track=Track(t=jnp.linspace(0,3,5),fields={"T":jnp.full(5,293.15)})),**o},**s)
def args(kind,r):
    if kind=="batch": return (C0,(0.,3.),TE)
    if kind in("pfr","track"): return (C0,)
    if kind in("disp","dispN","tis"): return (jnp.zeros(2),(0.,3.),TE)
    return (jnp.zeros((4,2)).at[0,0].set(1.),(0.,3.),TE)
def sol(kind,r): return np.asarray(r.solve(*args(kind,r),params=r.model.default_parameters()).C)
def sens(kind,r):
    if kind=="track": return np.zeros(1)
    return np.asarray(r.solve_sensitivity(*args(kind,r),params=r.model.default_parameters(),sens_params=list(r.model.parameters)[:1])[1])
NEW={"batch":dict(conditions=cond(1,300.)),"pfr":dict(length=1.,velocity=1.,conditions=cond(6),n_points=9),"disp":dict(length=1.,velocity=1.,geometry=AG(length=1.,n_cells=6) if AG else 0,conditions=cond(6)),"dispN":dict(velocity=1.,length=1.),
 "tis":dict(residence_time=1.,conditions=cond(3),n_tanks=5),"bio":dict(n_layers=5,thickness=.05,area_per_volume=40.,boundary_layer=.02,dilution_rate=2.,clamp_bulk=True,packing_fraction=.5,diffusivity=5.,feed=jnp.array([3.,0.]),soluble_mask=jnp.array([True,False]),fixed_mask=jnp.array([False,False])),
 "track":dict(track=Track(t=jnp.linspace(0,1,5),fields={"T":jnp.full(5,293.15)}),n_save=3)}
def close(a,b): return a.shape==b.shape and np.allclose(a,b,rtol=1e-6,atol=1e-9)
for kind in sys.argv[1:] or list(NEW):
    try: b=mk(kind); base=sol(kind,b); bs=sens(kind,b)
    except Exception as e: print(kind,"BUILD",type(e).__name__,str(e)[:200]); continue
    pub=[a for a in dir(b) if a[0]!="_" and not callable(getattr(b,a))]
    print(f"== {kind}: {pub}")
    for a in pub:
        if a in('adjoint','diff','dtmax','factormax','max_steps','order','solver','model','atol_reference_scale','integrator'): continue
        r=mk(kind)
        try: v=getattr(r,a); setattr(r,a,v); ok="same" if close(sol(kind,r),base) else "CHANGED"
        except Exception as e: ok=f"{type(e).__name__}: {str(e)[:60]}"
        if ok!="same": print(f"   put its own value back .{a}: {ok}")
    for a,v in {**NEW[kind],"rtol":1e-5}.items():
        try: R=mk(kind,**{a:v}) if a in NEW[kind] else None; want=sol(kind,R) if R else base; ws=sens(kind,R) if R else bs
        except Exception as e: want=ws=None
        if kind=='bio' and a in('n_layers','feed','dilution_rate','clamp_bulk','rtol'): continue
        out=[]
        for when in("before","after"):
            r=mk(kind)
            if when=="after": sol(kind,r); sens(kind,r)
            try: setattr(r,a,v)
            except Exception as e: out.append(f"{when}: refused ({type(e).__name__})"); continue
            for lab,fn,w,o in(("solve",sol,want,base),("sens",sens,ws,bs)):
                if kind=="track" and lab=="sens": continue
                try:
                    g=fn(kind,r)
                    if a in NEW[kind]: out.append(f"{when} {lab}: "+("USED" if w is not None and close(g,w) else "ignored" if close(g,o) else "PARTLY/WRONG")+("(=old)" if w is not None and close(w,o) else ""))
                    else: out.append(f"{when} {lab}: "+("ok" if g.shape==o.shape and np.allclose(g,o,rtol=1e-2,atol=1e-3) else "WRONG"))
                except Exception as e: out.append(f"{when} {lab}: {type(e).__name__}")
        print(f"   .{a}: "+"; ".join(out),flush=True)
    r=mk(kind); sol(kind,r)
    for lab,f in(("copy",copy.copy),("deepcopy",copy.deepcopy),("pickle",lambda q:pickle.loads(pickle.dumps(q)))):
        try: q=f(r); print(f"   {lab}:",("ok" if close(sol(kind,q),base) else "WRONG"),flush=True)
        except Exception as e: print(f"   {lab}: {type(e).__name__}: {str(e)[:90]}",flush=True)
