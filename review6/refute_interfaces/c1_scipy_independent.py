"""Four asm1 tanks in series, feed constant 5 d then ramped over 1 d. RIGHT by scipy: my own hand-written tanks-in-series
right-hand side (only the kinetics model.dCdt is aquakin's), Radau at rtol 1e-10, central FD at two steps. GOT: jax.grad default."""
import aquakin, jax, numpy as np, jax.numpy as jnp
from scipy.integrate import solve_ivp
import sys; sys.argv=["x","1.0","5.0"]; import pathlib
exec(pathlib.Path("../interfaces/t10_time_column_grad.py").read_text().split('ks=("')[0])
u=p.units["t0"]; cond={k:jnp.asarray([v]) for k,v in {"T":293.15}.items()}
iSO=a.species_index["SO"]; n=len(a.species)
sat=float(u.aeration.do_sat) if getattr(u.aeration,"do_sat",None) is not None else 8.0
print("do_sat",sat)
ap=np.asarray(a.default_parameters()); cd={**a.default_conditions().fields,'T':jnp.asarray([293.15])}; kin=jax.jit(jax.vmap(lambda c,q:a.dCdt(c,q,cd,0),in_axes=(0,None)))
tt=np.array([0,t1,t1+ramp,60.])
def F(t,y,q):
    Y=y.reshape(4,n); cin=np.array([np.interp(t,tt,C[:,j]) for j in range(n)]); up=np.vstack([cin,Y[:3]])
    d=1000./300.*(up-Y)+np.asarray(kin(jnp.asarray(Y),jnp.asarray(q))); d[:,iSO]+=120.*(sat-Y[:,iSO]); return d.ravel()
y0=np.concatenate([np.asarray(p._split_state(p.initial_state())[f"t{i}"]) for i in range(4)])
yy=np.abs(y0)+.7
print("RHS mine vs plant", np.abs(F(5.4,yy,ap)-np.asarray(p._rhs(5.4,jnp.asarray(yy),v0))).max())
def sol(q):
    y,t=y0,0.
    for e in (t1,t1+ramp,T): # restart on the kinks
        y=solve_ivp(F,(t,e),y,method="BDF",rtol=1e-10,atol=1e-11,args=(q,)).y[:,-1]; t=e
    return y[3*n+a.species_index["SNH"]]
i=list(a.param_index).index("muA")
for h in (3e-3,1e-3):
    qp,qm=ap.copy(),ap.copy(); qp[i]*=1+h; qm[i]*=1-h; print("RIGHT scipy fd",h,(sol(qp)-sol(qm))/(2*h*ap[i]),flush=True)
print("GOT ",jax.grad(lambda v:f(v))(v0)[p.parameter_index("asm1.muA")])
