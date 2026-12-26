"""Prototype: per-day defaults an older aquakin wrote as plain numbers into a flowsheet on another clock."""
import dataclasses, re, yaml
from aquakin.plant import Plant
from aquakin.plant.clock_defaults import PER_DAY
OLD=re.compile(r"^0\.[0-6]\.\d+$")
def walk(obj,where,seen):
    if id(obj) in seen or not dataclasses.is_dataclass(obj) or isinstance(obj,type): return
    seen.add(id(obj))
    for f in dataclasses.fields(obj):
        v=getattr(obj,f.name,None)
        if PER_DAY in f.metadata:
            value,_=f.metadata[PER_DAY]
            if isinstance(v,(int,float)) and float(v)==value: yield f"{where}.{f.name}",v,obj
        elif dataclasses.is_dataclass(v): yield from walk(v,f"{where}.{f.name}",seen)
def suspects(path):
    data=yaml.safe_load(open(path)); clock=((data.get("options") or {}).get("time_unit") or "d")
    if clock in ("d","day") or not OLD.match(str(data.get("aquakin",""))): return []
    plant=Plant.from_spec(path); out=[]
    for n,u in plant.units.items():
        for where,v,obj in walk(u,n,set()):
            if hasattr(obj,"do_setpoint") and obj.do_setpoint is None: continue  # the loop's tuning is not used
            out.append((where,v))
    return out
