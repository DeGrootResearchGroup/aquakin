"""The size of a disagreement off_j = |J_pat^T kappa - exact|_j against two floors, for the backward stages of a gradient (prototype on pr/cb, no repair):
  AD : S_j = sum_i |kappa_i| R_i / (|y_j|+1), R_i = sum_j |J_ij||y_j| + |f_i|        SYS: S_j = max_l |kappa_l y_l| / (dt (|y_j|+1))
Per stage: the largest off_j/S_j over the states with off_j > 1e-9 of their own terms (what a floor must decide). NOISE (right pattern): the floor must be above its maximum. SIGNAL (missed entry): below what the stages show."""
import sys,jax,jax.numpy as jnp,numpy as np
from typing import Any
from aquakin.integrate import pattern_miss as P, discrete_adjoint as DA
REC=[]; DENSE=[False]
def sc(self,Ys,params_,dt,lam,builder=None):
    A,b,diag,n,s=self.A,self.b,self.diag,self.n,self.s; f=lambda y:self.primal(0.0,y,params_); pat=isinstance(builder,P.PatternedJacobian)
    Js=jax.vmap(lambda Y:builder.build(f,Y,jnp.zeros_like(Y))[0])(Ys) if pat else jax.vmap(jax.jacfwd(f) if builder is None else lambda Y:builder(f,Y))(Ys)
    Y:list[Any]=[None]*s; k:list[Any]=[None]*s
    for i in range(s-1,-1,-1):
        r=dt*b[i]*lam
        for j in range(i+1,s): r=r+dt*A[j,i]*Y[j]
        J=Js[i]; Jt=J
        if pat and DENSE[0]: J=jax.jacfwd(f)(Ys[i])  # kappa as after repair
        Y[i]=jnp.linalg.solve(jnp.eye(n)-dt*diag[i]*J.T,J.T@r); k[i]=r+dt*diag[i]*Y[i]
        if pat:
            fy,v=jax.vjp(f,Ys[i]); ex=v(k[i])[0]; J=Jt; off=jnp.abs(ex-J.T@k[i]); t=jnp.abs(J.T)@jnp.abs(k[i])+jnp.abs(ex); y=jnp.abs(Ys[i]); a=jnp.abs(k[i])
            ad=jnp.sum(a*(jnp.abs(J)@y+jnp.abs(fy)))/(y+1.); sy=jnp.max(a*y)/(dt*(y+1.)); hit=off>1e-9*t; q=lambda S:jnp.where(hit&(S>0),off/jnp.where(S>0,S,1.),0.); u,w=q(ad),q(sy)
            jax.debug.callback(lambda *z:REC.append(tuple(map(float,z))),jnp.max(u),jnp.argmax(u),jnp.max(w),jnp.argmax(w),dt,jnp.max(jnp.where(t>0,off/jnp.where(t>0,t,1.),0.)),jnp.max(jnp.where(ad>0,off/jnp.where(ad>0,ad,1.),0.)),jnp.max(jnp.where((off>1e-15*ad)&(t>0),off/jnp.where(t>0,t,1.),0.)))
    return jnp.stack(Y),jnp.stack(k),P.PatternMiss.none(lam.dtype)
DA._EsdirkStages.stage_cotangents=sc
def take():
    jax.effects_barrier(); A=np.array(REC); REC.clear(); return A
