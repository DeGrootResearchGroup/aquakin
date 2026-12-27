"""Another check without a trial direction: the backward stage solves kappa = rhs + dt g J^T kappa with the patterned J. One exact reverse product J^T kappa at that kappa tells whether it holds, column by column, against each column's own terms.
patch() puts it in place of the forward trial."""
import jax,jax.numpy as jnp
from aquakin.integrate import pattern_miss as P, discrete_adjoint as DA
from typing import Any
REC=[]; FLOOR=1e-12
def patch(record=False,kap=False,ad=False,sysw=0.):
    def sc(self,Ys,params_,dt,lam,builder=None):
        A,b,diag,n,s=self.A,self.b,self.diag,self.n,self.s; f=lambda y:self.primal(0.0,y,params_); pat=isinstance(builder,P.PatternedJacobian)
        Js=jax.vmap(lambda Y:builder.build(f,Y,jnp.zeros_like(Y))[0])(Ys) if pat else jax.vmap(jax.jacfwd(f) if builder is None else lambda Y:builder(f,Y))(Ys)
        miss=P.PatternMiss.none(lam.dtype); Y:list[Any]=[None]*s; k:list[Any]=[None]*s
        for i in range(s-1,-1,-1):
            r=dt*b[i]*lam
            for j in range(i+1,s): r=r+dt*A[j,i]*Y[j]
            J=Js[i]; Y[i]=jnp.linalg.solve(jnp.eye(n)-dt*diag[i]*J.T,J.T@r); k[i]=r+dt*diag[i]*Y[i]
            if pat:
                ex=jax.vjp(f,Ys[i])[1](k[i])[0]; off=jnp.abs(ex-J.T@k[i]); t=jnp.abs(J.T)@jnp.abs(k[i])+jnp.abs(ex); t=t+(float(ad)*jnp.abs(k[i])/dt if ad else 0.); big=lambda w:w*jnp.max(jnp.abs(k[i]*Ys[i]))/(dt*(jnp.abs(Ys[i])+1.)); t0=t; t=t+big(sysw); q=jnp.where(t>jnp.finfo(t.dtype).tiny*1e16,off/jnp.where(t>0,t,1.),0.); a=jnp.argmax(q)
                if kap:  # by how much the mismatch changes the stage's own cotangent, where it is above round-off
                    c=jnp.maximum(jnp.abs(k[i]),jnp.abs(r)); q2=jnp.where(off>FLOOR*t,dt*diag[i]*off/jnp.where(c>0,c,jnp.finfo(c.dtype).tiny),0.); q=jnp.where(jnp.isnan(ex),jnp.nan,q2); a=jnp.argmax(q)
                if record:
                    def ra(w): u=t0+(w*jnp.abs(k[i])/dt if w<2 else big(1e-5)); z=jnp.where(u>jnp.finfo(u.dtype).tiny*1e16,off/jnp.where(u>0,u,1.),0.); return z
                    qs=[ra(w) for w in(0.,1e-4,1.,9.)]; jax.debug.callback(lambda *z:REC.append(tuple(map(float,z))),*[x for z in qs for x in(jnp.max(z),jnp.argmax(z))],k[i][jnp.argmax(qs[0])],jnp.max(jnp.abs(k[i])),dt)
                miss=miss.worst(P.PatternMiss(jnp.zeros(()) if record else q[a],a.astype(jnp.int32),jnp.zeros((),jnp.int32)))
        return jnp.stack(Y),jnp.stack(k),miss
    DA._EsdirkStages.stage_cotangents=sc
