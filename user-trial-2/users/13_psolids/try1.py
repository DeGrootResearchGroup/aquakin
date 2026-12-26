from plantlib import *
import warnings
for iss,mode in [(0,"naive"),(90,"naive"),(90,"xtss")]:
    p=build(iss,mode); print(p.check().summary())
    ss,sol,par=solve(p,mode)
    n=p.named_state(ss.state)
    print("aer",{k:round(v,3) for k,v in n["aer"].items()})
    for s in ("effluent","wastage","underflow"):
        st=sol.stream(s); print(s,float(st.Q[0]),{k:round(float(st.C_named(k)[0]),2) for k in ("XTSS","SNH4","SNO3","SPO4","XPAO","XPP")}, "derived",float(aquakin.derived_TSS(st)[0]))
    ev=p.evaluate(sol); print(ev.effluent); print(ev.sludge); print(ev.notes); print(p.sludge_age(sol).summary())
    for w in p.mass_balance(sol).summary().splitlines(): print(w)
