import warnings, tempfile, os, itertools, math, sys, traceback
import numpy as np, jax, jax.numpy as jnp, aquakin
D=tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(__file__)))
_n=itertools.count()
def w(name,text):
    p=os.path.join(D,name); open(p,"w").write(text); return p
def load(text,**k):
    p=w(f"m{next(_n)}.yaml",text)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        m=aquakin.load_model_from_file(p,**k)
    m_w=[str(x.message)[:230] for x in ws]
    return m,m_w
def dc(m,C=None,p=None,**cond):
    C=m.default_concentrations() if C is None else jnp.asarray(C,float)
    p=m.default_parameters() if p is None else p
    c=m.default_conditions()
    if cond: c=c.with_(**cond)
    return np.asarray(m.dCdt(C,p,c.fields,0))
def show(label,text,f=lambda m:dc(m),**k):
    try:
        m,ws=load(text,**k)
        print(f"[{label}] LOADED ->",f(m), ("| WARN: "+" || ".join(ws)) if ws else "")
    except Exception as e:
        s=str(e).replace("\n"," ")
        s=s.split(".yaml: ",1)[-1]
        print(f"[{label}] {type(e).__name__}: {s[:260]}")
