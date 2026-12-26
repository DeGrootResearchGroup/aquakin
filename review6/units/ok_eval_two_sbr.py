"""plant.evaluate with two asm1 SBRs of unequal cycles, coarse vs fine; RIGHT = loads by hand on a fine grid split at switches."""
from common import *
from aquakin.plant.phase_switches import switches_in
m=aquakin.load_model("asm1")
def sbr(n,f,o):
    ph=[SBRPhase("fill",.05*f,feed=True),SBRPhase("react",.1*f,kla=120.),SBRPhase("settle",.04*f,settle=True),SBRPhase("decant",.04*f,decant=True),SBRPhase("waste",.01*f,waste=True),SBRPhase("idle",.01*f)]
    return SBRUnit(n,m,ph,full_volume=1000.,feed_flow=400/(.05*f),decant_flow=380/(.04*f),waste_flow=15/(.01*f),settling=InterfaceSettling(v_settle=60.,area=200.),feed="storage",storage_volume=500.,cycle_origin=o,initial_fraction=.5,conditions={"T":293.15})
p=Plant("p",time_unit="d"); p.add_unit(RatioSplitter("sp",m,{"a":.58,"b":.42})); p.add_unit(sbr("s1",1.,0.)); p.add_unit(sbr("s2",1.37,.03)); p.add_unit(MixerUnit("mx",["a","b"],m))
for a,b in (("sp.a","s1.feed"),("sp.b","s2.feed"),("s1.effluent","mx.a"),("s2.effluent","mx.b")): p.connect(a,b)
p.add_influent("in",InfluentExpression(m,Q="2850*(1+0.2*sin(2*pi*t))",composition=dict(SS=60.,XS=150.,XI=40.,SNH=30.,SALK=7.,SI=30.,XB_H=20.,XB_A=1.)),to="sp.in")
p.effluent_endpoint="mx.out"; p.register_stream("effluent","mx.out")
T=2.; sw=[x for x in switches_in(p,0,T) if 0<x<T]
g=np.unique(np.concatenate([np.linspace(0,T,4001)]+[[x-1e-9,x+1e-9] for x in sw]))
s=p.solve((0.,T),t_eval=jnp.asarray(g)); e=p.stream(s,"effluent"); Q=np.asarray(e.Q); C=np.asarray(e.C); ix=m.species_index
vol=np.trapezoid(Q,g); print("RIGHT flow",vol/T,"SNH",np.trapezoid(Q*C[:,ix["SNH"]],g)/vol,"XI",np.trapezoid(Q*C[:,ix["XI"]],g)/vol)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    for n in(9,49,4001):
        c=p.solve((0.,T),t_eval=jnp.linspace(0,T,n)); r=p.evaluate(c); print(n,str(r.summary() if hasattr(r,"summary") else r)[:1800])
print({str(x.message)[:150] for x in w})
