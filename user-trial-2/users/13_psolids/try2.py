from plantlib import *
prev=None
for iss,mode in [(0,"naive"),(90,"naive"),(90,"xtss"),(90,"xmeoh")]:
    p=build(iss,mode,Qw=360.)
    ss,sol,par=solve(p,mode,y0=prev); prev=ss.state
    n=p.named_state(ss.state)
    print("aer",{k:round(n["aer"][k],3) for k in ("SNH4","SNO3","SPO4","XAUT","XPAO","XPP","XTSS","XMeOH")}, "derived",float(aquakin.derived_TSS(sol.stream("to_clar"))[0]))
    for s in ("effluent","wastage"):
        st=sol.stream(s); print("  ",s,float(st.Q[0]),{k:round(float(st.C_named(k)[0]),2) for k in ("XTSS","SNH4","SNO3","SPO4","XPAO","XPP")}, "derived",float(aquakin.derived_TSS(st)[0]))
    ev=p.evaluate(sol); print("  evaluate TSS",ev.effluent["TSS"]["mean"],"TP",ev.effluent["TP"]["mean"],ev.sludge); print("  notes",ev.notes)
    m=p.sludge_age(sol); print("  SRT",m.SRT,m.solids_inventory,m.solids_wasted,m.solids_effluent,m.mlss)
print(p.state_names()["clar"][:12])
