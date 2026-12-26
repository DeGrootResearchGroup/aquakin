"""Mutable objects a compiled plant shares with its live plant (every kind), and settings that differ after the rebuild."""
import warnings; warnings.simplefilter("ignore")
import dataclasses, types, sys, numpy as np, jax
import aquakin; print(aquakin.__file__)
from aquakin.core.model import CompiledModel
from aquakin.plant.derived import settings, snapshot
from tests.one_unit_plants import CASES, one_unit_plant
ATOM=(int,float,str,bool,bytes,complex,type(None),types.FunctionType,types.BuiltinFunctionType,type,types.ModuleType,CompiledModel,jax.Array)
def walk(o,path,out,seen,d=0):
    if isinstance(o,ATOM) or id(o) in seen or d>8: return
    seen.add(id(o)); 
    if isinstance(o,(tuple,frozenset)): 
        for i,v in enumerate(o): walk(v,f"{path}[{i}]",out,seen,d+1); 
        return
    if isinstance(o,(dict,types.MappingProxyType)):
        if isinstance(o,dict): out[id(o)]=(path,o)
        for k,v in o.items(): walk(v,f"{path}[{k!r}]",out,seen,d+1)
        return
    if isinstance(o,(list,set)):
        out[id(o)]=(path,o)
        for i,v in enumerate(o): walk(v,f"{path}[{i}]",out,seen,d+1)
        return
    if isinstance(o,np.ndarray):
        if o.flags.writeable: out[id(o)]=(path,o)
        return
    if hasattr(o,"__dict__"):
        frozen=dataclasses.is_dataclass(o) and type(o).__dataclass_params__.frozen
        if not frozen: out[id(o)]=(path,o)
        for k,v in vars(o).items(): walk(v,f"{path}.{k}",out,seen,d+1)
for kind in sorted(CASES):
    p=one_unit_plant(kind).plant; p.default_parameters()
    try: c=p.compile()
    except Exception as e: print(kind,"REFUSED",e); continue
    a,b={}, {}
    for n in p.units:
        s=set(); walk(p.units[n],n,a,s); s=set(); walk(c.units[n],n,b,s)
    for n in p.influents:
        s=set(); walk(p.influents[n],n,a,s); s=set(); walk(c.influents[n],n,b,s)
    for i,(x,y) in enumerate(zip(p.connections,c.connections)):
        walk(x,f"conn{i}",a,set()); walk(y,f"conn{i}",b,set())
    sh=[(a[i][0],type(a[i][1]).__name__) for i in a if i in b]
    print(kind,"shared:",sh)
    for n in p.units:
        A,B=settings(p.units[n]),settings(c.units[n])
        for k in A:
            if snapshot(A[k])!=snapshot(B[k]) : print("   differs",n,k,A[k],B[k])
