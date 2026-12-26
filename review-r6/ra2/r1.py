import warnings,sys,time; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp
from aquakin.plant import *
print(aquakin.__file__)
import os
from pathlib import Path
names=sorted(p.stem for p in Path(aquakin.__file__).parent.joinpath("models").rglob("*.yaml") if "parameter_sets" not in str(p))
tus={}
for n in names:
    try: tus.setdefault(aquakin.load_model(n).time_unit,[]).append(n)
    except Exception as e: tus.setdefault("ERR",[]).append((n,str(e)[:60]))
print(tus)
a=aquakin.load_model("asm1"); ix=a.species_index
feed={"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,"SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}
sec={"d":86400,"h":3600,"min":60,"s":1}
def mle(tu):
    f=sec[tu]/86400
    p=Plant("p",time_unit=tu); C={"T":288.15}
    p.add_unit(aquakin.CSTRUnit("ax",a,volume=2000.,input_port_names=["in","ras","mlr"],conditions=C))
    p.add_unit(aquakin.CSTRUnit("ox",a,volume=4000.,input_port_names=["in"],conditions=C,aeration=aquakin.Aeration(kla=120.*f)))
    p.add_unit(SplitterUnit("sp",a,output_flows={"mlr":Remainder} if 0 else {"mlr":50000.*f},remainder_port="out") if False else SplitterUnit("sp",a,output_flows={"mlr":50000.*f,"out":"remainder"}))
    p.add_unit(IdealClarifier("cl",a,underflow_Q=18000.*f))
    p.add_unit(SplitterUnit("w",a,output_flows={"was":400.*f,"ras":"remainder"}))
    p.add_influent("f",a.influent(feed,Q=18446.,T=288.15),to="ax.in")
    return p
if len(sys.argv)>1:
    import inspect; print(inspect.signature(SplitterUnit),inspect.signature(IdealClarifier)); sys.exit()
