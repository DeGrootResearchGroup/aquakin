# Independent size check: docs' AS line, a storage tank and a contactor on each clock
import warnings,time; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp
from aquakin.plant import SetpointSplitter, TakacsClarifier
print(aquakin.__file__)
model=aquakin.load_model("asm1"); ix=model.species_index
feed={"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,"SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}
sec={"d":86400,"h":3600,"min":60,"s":1}
def as_line(tu):
    f=sec[tu]/86400
    line=aquakin.Plant("l",time_unit=tu)
    line.add_unit(aquakin.CSTRUnit("anoxic",model,volume=2000.,input_port_names=["feed","ras","nitrate"],conditions={"T":288.15}))
    line.add_unit(aquakin.CSTRUnit("aerobic",model,volume=4000.,input_port_names=["in"],conditions={"T":288.15},aeration=aquakin.Aeration(kla=240.*f)))
    line.add_unit(SetpointSplitter("aerobic_split",model,{"nitrate":55000.*f},remainder_port="to_clarifier"))
    line.add_unit(TakacsClarifier("clarifier",model,area=1500.,height=4.,underflow_Q=18846.*f))
    line.add_unit(SetpointSplitter("sludge_split",model,{"ras":18446.*f},remainder_port="was"))
    line.add_influent("feed",model.influent(feed,Q=18446.),to="anoxic.feed")
    for a,b in (("anoxic","aerobic"),("aerobic","aerobic_split"),("aerobic_split.to_clarifier","clarifier"),("aerobic_split.nitrate","anoxic.nitrate"),("clarifier.underflow","sludge_split"),("sludge_split.ras","anoxic.ras")): line.connect(a,b)
    line.register_stream("effluent","clarifier.overflow")
    return line
def show(tag,p,r,tu,w):
    y=p.states_by_unit(r.state)["aerobic"]
    print(tag,{k:round(float(y[ix[k]]),3) for k in ("SS","SNH","SNO","XB_H","XB_A")},"conv",bool(r.converged),r.method,"it",r.iterations,f"res {float(r.residual):.1e}", None if r.time is None else round(r.time*sec[tu]/86400,1),"warn",[str(x.message)[:80] for x in w][:2],flush=True)
for tu in ("d","h","min","s"):
    p=as_line(tu)
    for tag,fn in (("PTC",lambda:p.steady_state()),("PTC tol scaled",lambda:p.steady_state(tol=1e-6*sec[tu]/86400)),("FWD",lambda:p.run_to_steady_state(max_time=1000*86400/sec[tu]))):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: r=fn(); show(tu+" "+tag,p,r,tu,w)
            except Exception as e: print(tu,tag,type(e).__name__,str(e)[:200],flush=True)
