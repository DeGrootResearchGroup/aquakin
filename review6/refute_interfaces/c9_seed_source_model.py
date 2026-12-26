"""Two recycles: RAS (seeded, asm1) and digester reject through ADM1toASM1 seeded as the docs say, in the
destination's model. RIGHT: the seed is only a starting guess, so the solve must equal the unseeded one."""
import numpy as np, aquakin, jax.numpy as jnp
from aquakin.plant import *
from aquakin.plant import ASM1toADM1, ADM1toASM1, ADM1DigesterUnit, IdealThickener, MixerUnit, RatioSplitter
from aquakin.plant.streams import Stream
a=aquakin.load_model("asm1"); d=aquakin.load_model("adm1")
F={"SI":30.,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"XB_A":1.,"SNH":31.56,"SND":6.,"XND":10.,"SALK":7.}
def build(s1,s2):
    p=aquakin.Plant("p",time_unit="d")
    p.add_unit(MixerUnit("mix",model=a,input_port_names=["f","rej","ras"]))
    p.add_unit(aquakin.CSTRUnit("t1",a,volume=300.,input_port_names=["in"],conditions={"T":288.15},aeration=aquakin.Aeration(kla=80.)))
    p.add_unit(RatioSplitter("sp",model=a,output_port_ratios={"ras":.5,"on":.5}))
    p.add_unit(IdealThickener("th",a,target_tss_percent=3.0)); p.add_unit(ADM1DigesterUnit("dig",d,volume=200.))
    p.add_influent("f",a.influent(F,Q=1000.,T=288.15) if True else None,to="mix.f")
    p.connect("mix","t1");p.connect("t1","sp");p.connect("sp.on","th")
    seed=lambda on,m=a:Stream(Q=jnp.asarray(5.),C=m.default_concentrations(),model=m,scalars={"T":jnp.asarray(288.15)}) if on else None
    p.connect("sp.ras","mix.ras",initial_value=seed(s1))
    p.connect("th.underflow","dig",translator=ASM1toADM1(a,d))
    p.connect("dig","mix.rej",translator=ADM1toASM1(d,a),initial_value=seed(s2,d))
    return p
base=None
for s in((False,False),(True,False),(False,True),(True,True)):
    try:
        p=build(*s); r=np.asarray(p.solve(t_span=(0,5.),t_eval=np.array([5.])).state[-1]); st=p._split_state(jnp.asarray(r)); r=np.concatenate([np.asarray(st["t1"]),np.asarray(st["dig"])])
        base=r if base is None else base
        print(s,p._recycle_keys,"max rel diff %.2g"%np.max(np.abs(r-base)/(np.abs(base)+1e-9)))
    except Exception as e: print(s,type(e).__name__,str(e)[:400])
p=build(False,False)
try:
    sp=p.to_spec(); print([c for c in sp["connections"] if isinstance(c,dict)])
except Exception as e: print("spec",type(e),e)
