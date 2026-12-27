import numpy as np,dataclasses,jax
def flat(x,pre="",seen=None,depth=0):
    """every float / array of floats / note in a result object, by path"""
    o={}
    if depth>6 or x is None: return o
    if isinstance(x,(bool,)): return {pre:str(x)}
    if isinstance(x,(int,float,np.floating)): return {pre:[float(x).hex()]}
    if isinstance(x,str): return {pre:x}
    if hasattr(x,"dtype") and hasattr(x,"shape"):
        a=np.asarray(x); return {pre:[float(v).hex() for v in a.ravel()[:4000]]} if a.dtype.kind in "fi" else {pre:str(a)[:200]}
    if isinstance(x,dict):
        for k,v in x.items(): o.update(flat(v,f"{pre}.{k}",seen,depth+1))
        return o
    if isinstance(x,(list,tuple)):
        for i,v in enumerate(x): o.update(flat(v,f"{pre}[{i}]",seen,depth+1))
        return o
    if dataclasses.is_dataclass(x):
        for f in dataclasses.fields(x):
            if f.name in("plant","solution","model","sol","settings","params"): continue
            o.update(flat(getattr(x,f.name,None),f"{pre}.{f.name}",seen,depth+1))
    return o
