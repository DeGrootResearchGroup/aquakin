from lib import *
for tu in ("d","h","min"):
    p=aquakin.Plant.from_spec(f"work/clk/{tu}/flowsheet.yaml")
    for tol in (None,1e-12):
        r=p.steady_state(**({} if tol is None else {"tol":tol})); n=p.named_state(r.state)["aeration"]
        F={"d":1,"h":24,"min":1440}[tu]
        d=np.asarray(p.rhs(0.,r.state,p.default_parameters()))*F if hasattr(p,"rhs") else None
        print(tu,tol,bool(r.converged),{k:n[k] for k in("XB_H","XI","XP","SNH","XB_A")}, "max|dy/dt| per day rel", None if d is None else float(np.max(np.abs(d)/np.maximum(np.abs(np.asarray(r.state)),1e-3))), [a for a in dir(r) if a[0]!="_"][:12])
    st=r.state
