"""Random on/off expressions of time: switch times and unlocated count (each tree), and truth by a fine scan of the expression's step argument."""
import warnings; warnings.simplefilter('ignore')
import sys,os,json,numpy as np,jax.numpy as jnp,random,aquakin
from aquakin.core import time_expr as TE; TE._PIECE_PROBES=(1e-3,.2,.35,.8,.999)
from aquakin.core.time_expr import compile_time_expression
print(aquakin.__file__); R=random.Random(5); out=[]
def per(): return R.choice(["1","0.1","7","1/24","0.3","P","13","2.5"])
def saw(p): 
    s=R.choice(["","+0.37","-5","+0.2*%s"%p]); return R.choice([f"mod(t{s},{p})",f"(t{s}-{p}*floor((t{s})/{p}))",f"{p}*(t/{p}-floor(t/{p}))"])
def expr():
    k=R.randrange(9); p=per(); q=R.choice([p,p,p,f"2*{p}",per()]); c=round(R.uniform(-.3,1.3),3)
    if k<3: return f"step({c}*{p}-{saw(p)})"
    if k==3: return f"step(abs({saw(p)}-{c}*{p})-0.1*{p})"
    if k==4: return f"step({c}*{p}-{saw(p)})*step({saw(q)}-0.2*{q})"
    if k==5: return f"step({saw(p)}+{saw(q)}-{c}*{p})"
    if k==6: return f"step(mod(floor(t/{p}),{R.choice([2,3,7])})-{R.choice([.5,1.5])})"
    if k==7: return f"1e9*step({c}*1e9*{p}-1e9*{saw(p)})"
    return R.choice([f"step(sin(2*pi*t/{p})-{c})",f"step(floor(P)-{c})",f"step({c}-mod(P,3))*step({c}*{p}-{saw(p)})",f"step(mod(t,0)-{c})",f"step(mod(t*t,{p})-{c})",f"step({c}-t)+step(mod(t,Z)-1)"])
for n in range(300):
    e=expr()
    try:
        f=compile_time_expression(e,constants={"P":2.0,"Z":0.0}) 
    except Exception as x: out.append((e,type(x).__name__+str(x)[:90])); continue
    try: a=np.asarray(f.switch_times()).ravel(); r=np.asarray(f.repeating_switches()); u=int(f.unlocated_switches if not callable(f.unlocated_switches) else f.unlocated_switches())
    except Exception as x: out.append((e,"ERR "+type(x).__name__+str(x)[:80])); continue
    # truth on (0, 6): places where the value jumps
    miss=None
    if u==0:
        T=6.; g=np.linspace(0,T,300001)+3.3e-7; v=np.asarray(f(jnp.asarray(g))); v=np.broadcast_to(v,g.shape); j=np.flatnonzero(np.abs(np.diff(v))>1e-9*max(np.abs(v).max(),1e-9)*1e3)
        if "step" in e and len(j)<30000:
            known=[x for x in a if 0<=x<=T+1]
            for t0,p in r:
                if np.isfinite(p) and p>0 and np.isfinite(t0): k0=np.floor(-t0/p); known+=list(t0+p*np.arange(k0,k0+T/p+3))
            known=np.sort(np.array(known)) if len(known) else np.array([1e9]); d=[min(abs(known-g[i])) for i in j]; miss=float(max(d)) if d else 0.
    out.append((e,sorted(map(float,a)),sorted([list(map(float,x)) for x in r]),u,miss))
json.dump(out,open(f"rnd_{os.environ['TREE']}.json","w")); b=[o for o in out if len(o)==5 and o[4] is not None]; print(len(out),"checked by scan",len(b),"jumps not known",[(o[0],o[4]) for o in b if o[4]>3e-5][:8])
