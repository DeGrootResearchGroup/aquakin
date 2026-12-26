"""For each unit kind and each numeric setting: compile, edit the setting on the live plant in place, and compare the right-hand side and
outlet streams of (a) the compiled plant, with itself before (must be equal), (b) the live plant with a recompiled one, (c) with the plant reopened from its spec."""
import warnings; warnings.simplefilter("ignore")
import sys,numpy as np, jax, jax.numpy as jnp, aquakin, dataclasses
from aquakin.plant import Plant
from aquakin.plant.derived import settings
from tests.one_unit_plants import CASES, one_unit_plant
print(aquakin.__file__)
clock=sys.argv[1]; kinds=sys.argv[2:] or sorted(CASES)
def val(p):
    y=p.initial_state(); q=p.default_parameters()
    d=np.asarray(jax.jit(lambda y:p._rhs(jnp.asarray(.05),y,q))(y0 if y0.shape==y.shape else y))
    o=p.outputs_at(.05,y0 if y0.shape==y.shape else y)
    return np.concatenate([np.asarray(y),d,q]+[np.append(np.asarray(s.C),s.Q) for k,s in sorted(o.items())])
def rel(a,b):
    if a.shape!=b.shape: return 9.
    return float(np.max(np.abs(a-b)/(np.abs(a)+1e-9*np.max(np.abs(a))+1e-300)))
def t(f):
    try: return f()
    except Exception as e: return f"{type(e).__name__}: {str(e)[:110]}"
R=lambda a,b: a if isinstance(a,str) else b if isinstance(b,str) else (0 if (r:=rel(a,b))<1e-11 else round(r,6))
def bump(v):
    if isinstance(v,bool) or v is None: return []
    if isinstance(v,int): return [v+1]
    if isinstance(v,float): return [type(v)(v*0.8+ (0.1 if v==0 else 0)) if type(v) is not float else (v*.8 if v else .1)]
    return []
for k in kinds:
    base=one_unit_plant(k,clock=clock).plant; units=list(base.units)
    for n in units:
        if n.startswith("sink") or n=="buffer": continue
        for f,v in settings(base.units[n]).items():
            muts=[(f,None,b) for b in bump(v)]
            if isinstance(v,dict): muts+=[(f,kk,b) for kk,vv in v.items() for b in bump(vv)]
            for f,kk,new in muts:
                p=one_unit_plant(k,clock=clock).plant; y0=np.asarray(p.initial_state())*1.1+0.01
                c=p.compile(); a=val(c); val(p)
                u=p.units[n]
                if kk is None: setattr(u,f,new)
                else: getattr(u,f)[kk]=new
                l=t(lambda:val(p)); a2=t(lambda:val(c)); r=t(lambda:val(p.compile())); s=t(lambda:val(Plant.from_spec(p.to_spec())))
                x=(R(a,a2),R(l,r),R(l,s),"moved" if R(a,l)!=0 else "NO EFFECT")
                flag="" if x[0]==0 and x[1]==0 and x[2]==0 else " <<<"
                if flag or x[3]=="NO EFFECT": print(k,n,f,kk,v if kk is None else v[kk],"->",new,"| compiled moved",x[0],"| live-vs-recompiled",x[1],"| live-vs-spec",x[2],x[3],flag,flush=True)
    print("done",k,flush=True)
