import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp, tempfile, os
from aquakin.plant import Plant, SBRUnit, SBRPhase, LayeredSettling, InterfaceSettling
from aquakin.plant.influent import InfluentSeries
print(aquakin.__file__)
m=aquakin.load_model("asm1")
PER={"d":1.,"h":24.,"s":86400.}
def build(clock,settling,n=1):
    k=PER[clock]; H=k/24
    p=Plant("p",time_unit=clock)
    fc=dict(SI=30.,SS=70.,XI=50.,XS=200.,XB_H=1500.,SNH=30.,SND=7.,XND=10.,SALK=7.)
    for i in range(n):
        s=settling if not isinstance(settling,list) else settling[i]
        ph=[SBRPhase("fill",1*H,feed=True,kla=100/k),SBRPhase("react",1*H,kla=100/k),SBRPhase("settle",.5*H,settle=True),SBRPhase("decant",1*H,decant=True),SBRPhase("w",.25*H,waste=True),SBRPhase("idle",.25*H)]
        p.add_unit(SBRUnit(f"sbr{i}",m,phases=ph,full_volume=1000.,feed_flow=7200/k,decant_flow=7200/k,waste_flow=400/k,feed="storage",storage_volume=1500.,settling=s,conditions={"T":288.15}))
        kw={} 
        inf=InfluentSeries(t=jnp.array([0.,100*k]),Q=jnp.array([3600/k]*2),C=jnp.asarray(np.tile(np.asarray(m.concentrations(fc)),(2,1))),model=m)
        if hasattr(inf,'time_unit'):
            import dataclasses; inf=dataclasses.replace(inf,time_unit=clock)
        p.add_influent(f"f{i}",inf,to=f"sbr{i}.feed")
    return p
def dec(p,clock,i=0):
    H=PER[clock]/24; t=np.linspace(6.5*H,7.5*H,41)
    sol=p.solve((0,8*H),t_eval=jnp.asarray(np.r_[0,t,7.6*H]),rtol=1e-7,atol=1e-7)
    o=sol.stream(f"sbr{i}.effluent"); w=sol.stream(f"sbr{i}.waste"); X=lambda C:sum(np.asarray(C)[:,m.species_index[s]] for s in ("XI","XS","XB_H","XB_A","XP"))
    q=np.asarray(o.Q)[2:-2]; return round(float((q*X(o.C)[2:-2]).sum()/q.sum()),4), round(float(X(w.C)[-1]),3)
def show(tag,f):
    try: print(f"{tag:58s} {f()}")
    except Exception as e: print(f"{tag:58s} ERR {type(e).__name__}: {str(e)[:150]}")
L=lambda **k: LayeredSettling(area=250.,**k)
for c in "dhs": show(f"{c} default",lambda:dec(build(c,L()),c))
for c in "dhs": show(f"{c} own v=200/d",lambda:dec(build(c,L(v_settle=200/PER[c])),c))
for c in "dh":
    show(f"{c} own v=100/d explicitly = default",lambda:dec(build(c,L(v_settle=100/PER[c])),c))
    def after(remix,through):
        s=L(**({"remix_rate":1000/PER[c]} if remix else {})); p=build(c,s); a=dec(p,c)
        (s if through=="mine" else p.units["sbr0"].settling).v_settle=200/PER[c]
        return a,dec(p,c)
    show(f"{c} edit unit.settling.v after solve",lambda:after(False,"unit"))
    show(f"{c} edit my settling object after solve",lambda:after(False,"mine"))
    show(f"{c} remix given, edit unit.settling",lambda:after(True,"unit"))
    show(f"{c} remix given, edit my settling object",lambda:after(True,"mine"))
    def before():
        s=L(remix_rate=1000/PER[c]); p=build(c,s); s.v_settle=200/PER[c]; return dec(p,c)
    show(f"{c} edit my object before solve",before)
def scale():
    s=L(); s.v_settle=s.v_settle*2; return dec(build("d",s),"d")
show("s.v_settle*2 before build",scale)
show("repr",lambda:repr(L()))
def shared():
    s=L(); p=build("h",s,n=2); return dec(p,"h",0),dec(p,"h",1)
show("one settler in two SBRs",shared)
def spec():
    p=build("h",L()); d=p.to_spec(); u=[x for x in d["units"] if x["name"]=="sbr0"] if isinstance(d["units"],list) else d["units"]["sbr0"]
    r=str(u); i=r.find("settling"); q=Plant.from_spec(d); return r[i:i+170], q.units["sbr0"].settling
show("to_spec h",spec)
show("interface h",lambda:dec(build("h",InterfaceSettling(v_settle=100/24,area=250.)),"h"))
show("interface d",lambda:dec(build("d",InterfaceSettling(v_settle=100.,area=250.)),"d"))
