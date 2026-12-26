import warnings; warnings.filterwarnings("ignore")
from plant_lib import *
from aquakin.plant import oxygen_saturation as osat
for T in (9.,20.,21.):
    p,s,sol,r=design_case(5000.,15000.,20.,T)
    st=p.named_state(s.state); i=model.species.index("SO"); par=model.default_parameters()
    ca=model.concentrations(st["aerobic1"]); cx=model.concentrations(st["anoxic"])
    cond={"T":jnp.array([T+273.15])}
    try: our=-float(model.dCdt(ca,par,cond,0)[i])*15.
    except Exception as e: print(repr(e)[:300]); help(model.dCdt); break
    Qt=14500*5/1000; need=our+Qt*(st["aerobic1"]["SO"]-st["anoxic"]["SO"])
    k=list(r["sig"].values())[0]; ratio=float(osat(T+273.15)/osat(293.15))
    f=1.024**(T-20)
    print(T,"OUR",our,"supply needed",need,"kLa route",k*f*(9.09*ratio-2)*15,"implied Cs",need/15/(k*f)+2,9.09*ratio,"anoxic SO",st["anoxic"]["SO"])
    d=p.solve(t_span=(0.,1.),t_eval=jnp.linspace(0.,1.,5),y0=s.state,params=sol.params)
    mb=p.mass_balance(d); N=mb["N"]; C=mb["COD"]
    print(" N in/out/gas",N.inflow/1e3,N.outflow/1e3,N.gas/1e3,"COD gas",C.gas/1e3,C.notes,N.notes)
    # hand N: stream N
    for nm in("effluent","wastage"):
        x=p.stream(sol,nm); c={q:float(v) for q,v in zip(model.species,x.C[0])}; Q=float(x.Q[0])/1000
        tot=Q*(c["SNO"]+c["SNH"]+c["SND"]+c["XND"]+.086*(c["XB_H"]+c["XB_A"])+.06*(c["XP"]+c["XI"])); cod=Q*sum(c[q] for q in("SI","SS","XI","XS","XB_H","XB_A","XP")); print("  ",nm,Q,"N",tot,"COD",cod,"NO3",Q*c["SNO"])
