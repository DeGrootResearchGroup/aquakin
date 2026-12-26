"""Digester-loop plant of t5: the colouring's augmented Jacobian against jacfwd along the trajectory."""
import aquakin, jax, numpy as np, jax.numpy as jnp
import t5_digester_loop_grad as m
from aquakin.integrate.colored_jacobian import materialize_colored_jacobian
from aquakin.integrate.seam import _autonomize
p=m.build(); v0=p.default_parameters(); te=np.array([0,.5,1.,1.0003,1.0007,1.001,1.1,2.,4.,8.]); z=p.solve(t_span=(0,8.),t_eval=te,rtol=1e-8)
p._colored.adjoint_jacobian_builder(0.,1e-6,1e-6); rf=p._colored._adjoint_builder[4]; pat=np.asarray(rf.pattern)!=0; col=np.asarray(rf.color_of)
names=[]
for u in p._state_layout:
    o,n=p._state_layout[u]; names+= [f"{u}.{s}" for s in p.units[u].model.species][:n]
names.append("TIME")
print("time col entries",[names[i] for i in np.flatnonzero(pat[:,-1])],"shares with",[names[j] for j in np.flatnonzero(col==col[-1])])
for i,t in enumerate(te):
    y=z.state[i]; f,_=p._recycle.cached_rhs(jnp.asarray(0.),p._split_state(y),v0); F,ya=_autonomize(f,y,t)
    g=lambda x:F(0.,x,v0)
    J=np.asarray(jax.jacfwd(g)(ya)); K=np.asarray(materialize_colored_jacobian(rf,g,ya)); D=np.abs(J-K); r=D/np.maximum(np.abs(J[:,:-1]).max(1,keepdims=True),1e-300)
    idx=sorted(np.argwhere(r>1e-7),key=lambda q:-r[tuple(q)]); print(t,len(idx),[(names[a],names[b],"%.3g vs %.3g"%(K[a,b],J[a,b])) for a,b in idx[:6]],flush=True)
