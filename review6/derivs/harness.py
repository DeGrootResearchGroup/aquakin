"""Compare every dynamic derivative route with central FD of the solve."""
import sys, warnings, time
import os; sys.path.insert(0,os.environ.get('AQ','/home/user/aquakin'))
import numpy as np, jax, jax.numpy as jnp
import aquakin
from aquakin.integrate._common import IntegratorConfig, DifferentiationConfig
RT=1e-9
def outputs(plant, eps=None):
    """all states and every material outlet's Q and C, at each save time, as one vector"""
    streams=[s for s in plant.list_streams()] if hasattr(plant,'list_streams') else []
    eps=[]
    for n,u in plant.units.items():
        for p in u.output_ports: eps.append(f"{n}.{p}")
    def f(sol):
        parts=[sol.state.reshape(-1)]
        for e in eps:
            s=plant.stream(sol,e)
            parts+= [jnp.ravel(s.Q), jnp.ravel(s.C)]
        return jnp.concatenate(parts)
    return f, eps
def compare(plant, names, t_span, t_eval, y0=None, params=None, hs=(1e-3,1e-4), routes=("fwd","rev","jvp"), rt=RT, label="", tol=2e-3, solve_kw={}, verbose=False):
    p0=plant.default_parameters() if params is None else params
    f,_=outputs(plant)
    te=jnp.asarray(t_eval)
    t0=time.time()
    def val(p): 
        return np.asarray(f(plant.solve(t_span,t_eval=te,params=p,y0=y0,rtol=rt,**solve_kw)))
    base=val(p0)
    rng=np.random.default_rng(0)
    # scaled random projection to 4 outputs
    sc=1/(np.abs(base)+1e-3*np.max(np.abs(base))*0+1e-6)
    sc=np.where(np.abs(base)>1e-9,1/np.maximum(np.abs(base),1e-9),0)
    W=rng.normal(size=(4,base.size))*sc
    Wj=jnp.asarray(W)
    idx=[plant.parameter_index(n) for n in names]
    fd={}
    for n,i in zip(names,idx):
        out=[]
        for h in hs:
            s=max(abs(float(p0[i])),1e-12); d=h*s if float(p0[i])!=0 else h
            out.append(W@(val(p0.at[i].add(d))-val(p0.at[i].add(-d)))/(2*d))
        fd[n]=out
    g=lambda sol: Wj@f(sol)
    res={}
    for r in routes:
        try:
            if r=="fwd": S=plant.dynamic_sensitivity(p0,output_fn=g,t_span=t_span,t_eval=te,wrt=names,mode="forward",y0=y0,rtol=rt)
            elif r=="fwdS": S=plant.dynamic_sensitivity(p0,output_fn=g,t_span=t_span,t_eval=te,wrt=names,mode="forward",y0=y0,rtol=rt,corrector="simultaneous")
            elif r=="rev": S=plant.dynamic_sensitivity(p0,output_fn=g,t_span=t_span,t_eval=te,wrt=names,mode="reverse",y0=y0,rtol=rt)
            elif r=="grad": 
                S=jax.jacrev(lambda th: g(plant.solve(t_span,t_eval=te,params=p0.at[jnp.asarray(idx)].set(th),y0=y0,rtol=rt,**solve_kw)))(p0[jnp.asarray(idx)])
            elif r=="jvp":
                S=jax.jacfwd(lambda th: g(plant.solve(t_span,t_eval=te,params=p0.at[jnp.asarray(idx)].set(th),y0=y0,rtol=rt,diff=DifferentiationConfig(mode="forward",method="through_solve"),**solve_kw)))(p0[jnp.asarray(idx)])
            res[r]=np.asarray(S)
        except Exception as e:
            res[r]=e; print(f"  {label} {r}: {type(e).__name__}: {str(e)[:300]}")
    bad=0
    for j,n in enumerate(names):
        a,b=fd[n]; den=max(np.linalg.norm(b),1e-300)
        th=abs(float(p0[idx[j]])) or 1.0
        line=f"  {label:22s}{n:28s} |dlng|={den*th:9.2e} FDerr={np.linalg.norm(a-b)/den:8.1e}"
        flag=""
        for r,S in res.items():
            if isinstance(S,Exception): continue
            e=np.linalg.norm(S[:,j]-b)/den if den*th>1e-10 else np.linalg.norm(S[:,j])*th
            line+=f" {r}={e:8.1e}"
            if not e<max(tol,3*np.linalg.norm(a-b)/den if den*th>1e-10 else 1e-6): flag=" <<<<<<"; 
        if flag: bad+=1
        if flag or verbose: print(line+flag,flush=True)
    print(f"  [{label}] {time.time()-t0:.0f}s bad={bad}",flush=True)
    return fd,res
