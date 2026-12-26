from model import *
print(VS,Qm); 
for k in KEYS: print(k, lab[k].mean().round(2), lab[k].std(ddof=1).round(2))
q=par(); print(pn[:3], pn[-3:], len(pn), q.shape)
C=feed(.25,.27,.17,.01)
s=p.steady_state(params=q,design={"influent":{"sludge":{"Q":jnp.array(Qm),"C":C}}},y0=None)
print(s.converged,s.iterations); print(outputs(s.state,q),pH(s.state,q))
sol=p.solve(t_span=(0.,.001),y0=s.state,params=q); g=p.digester_gas(sol)
print("lib Q",g.Q,"ch4",g.ch4,"-> Nm3 CH4", g.ch4/16.043*22.414, "mine", outputs(s.state,q)[0]*outputs(s.state,q)[1]/100)
