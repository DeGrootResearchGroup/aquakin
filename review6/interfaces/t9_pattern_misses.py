"""Which Jacobian entries along the trajectory does the stable-adjoint colouring pattern miss?"""
import sys, aquakin, jax, numpy as np, jax.numpy as jnp
import t5_digester_loop_grad as m
p=m.build(); v0=p.default_parameters()
te=np.array([0,.5,1.,2.,4.,8.]); z=p.solve(t_span=(0,8.),t_eval=te)
b=p._colored.adjoint_jacobian_builder(0.,1e-6,1e-6)
pat=np.asarray(p._colored._adjoint_builder[4].pattern).astype(bool); print("ok",p._colored._adjoint_builder[1:4])
names=[]
for u in p._state_layout:
    o,n=p._state_layout[u]; mod=p.units[u].model; names+= [f"{u}.{s}" for s in mod.species][:n]
from aquakin.plant import plant as _
for i,t in enumerate(te):
    y=z.state[i]; f,_=p._recycle.cached_rhs(jnp.asarray(t),p._split_state(y),v0)
    J=np.asarray(jax.jacfwd(lambda x:f(jnp.asarray(t),x,v0))(y))
    miss=(np.abs(J)>1e-9*np.abs(J).max(1,keepdims=True))&~pat[:-1,:-1]
    rel=np.abs(J)/np.abs(J).max(1,keepdims=True); idx=np.argwhere(miss); idx=sorted(idx,key=lambda ij:-rel[tuple(ij)])
    st=p._split_state(y); s,_=None,None
    print(t,len(idx),[(names[a],names[b],"%.3g"%J[a,b],"%.2g"%rel[a,b]) for a,b in idx[:8]])
    inp,_,_=p._unit_inputs_and_signals(jnp.asarray(t),st,v0); q=inp["dig"][list(inp["dig"])[0]]; print("   Qdig",float(q.Q),"th TSS", float(sum(inp["th"][list(inp["th"])[0]].C[m.a.species_index[s]] for s in("XI","XS","XB_H","XB_A","XP"))*.75), "XND t2",float(st["t2"][m.a.species_index["XND"]]))
