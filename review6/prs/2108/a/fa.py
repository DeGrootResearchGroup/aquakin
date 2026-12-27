"""False alarms: the largest mismatch the check sees in a gradient whose pattern is right (threshold 1e-9), for three trial steps: as it is (|y|+1), the cure (|y|, 1 where 0), and |y| + 1e-9. Nothing is repaired: the number is recorded and the coloured gradient compared with nothing."""
import sys,os; sys.path.insert(0,'/tmp/claude-0/s/258095737608/scratchpad/r6/prs/lfg')
from plants import *
from aquakin import *; from aquakin.integrate import pattern_miss as P
import aquakin.integrate.discrete_adjoint as DA
LAST=[None]; MX=np.zeros(3); N=[0]; WHERE=[None]*3
def dirs(y):
    bits=jax.lax.bitcast_convert_type(jnp.sum(y).astype(jnp.float64),jnp.uint32); key=jax.random.fold_in(jax.random.fold_in(jax.random.key(0),bits[0]),bits[1]); d=jax.random.uniform(key,y.shape,y.dtype,-1.,1.); r=d+jnp.where(d<0,-.5,.5); a=jnp.abs(y); return [r*(a+1.),r*jnp.where(y==0,1.,a),r*(a+1e-9)]
def checked(self,f,y):
    o,t=[],[]
    for v in dirs(y): J,pr=self.build(f,y,v); o.append(jnp.abs(J@v-pr)); t.append(jnp.abs(J)@jnp.abs(v)+jnp.abs(pr))
    return J,jnp.stack(o),jnp.stack(t)
def rec(z,w):
    N[0]+=1
    for i in range(3):
        if not z[i]<=MX[i]: MX[i]=z[i]; WHERE[i]=int(w[i])
def sm(kappa,off,terms):
    w=jnp.abs(kappa); F=w*off; z=jnp.max(F,1)/jnp.maximum(jnp.max(w*terms,1),jnp.finfo(float).tiny); jax.debug.callback(rec,z,jnp.argmax(F,1)); return P.PatternMiss.none(kappa.dtype)
ORIG=(P.PatternedJacobian.checked,P.step_miss); P.PatternedJacobian.checked=checked; P.step_miss=sm
def go(c,rtol=1e-6,order=3,low=False,scale=1.,T=.5,out='sum',p=None,y0=None,t0=0.,zero=False):
    if p is None: p,y0,_=make(c)
    q=p.default_parameters(); y=p.initial_state() if y0 is None else jnp.asarray(y0); y=y*scale; y=jnp.where(jnp.arange(y.size)%3==0,0.,y) if zero else y; MX[:]=0; N[0]=0; LAST[0]=p
    f=lambda z:(lambda s:jnp.sum(s.state[-1]/(1e-9+jnp.abs(y))) if out=='sum' else s.state[-1,out])(p.solve((t0,t0+T),jnp.array([t0+T]),params=z,y0=y,rtol=rtol,atol=rtol*1e-2*max(scale,1e-12),integrator=IntegratorConfig(order=order,colored_jacobian=True),diff=DifferentiationConfig(adjoint_low_memory=low)))
    s0=time.time()
    try: g=np.asarray(jax.grad(f)(q)); jax.effects_barrier(); r=f'finite {np.isfinite(g).all()}'
    except Exception as e: r=type(e).__name__+' '+str(e)[:120]
    b=p._colored._adjoint_builder; nm=lambda i:'-' if i is None else colored._state_label(p,i)
    print(f"{TREE} {c:22} rtol {rtol:g} order {order}{' lowmem' if low else ''}{f' scale {scale:g}' if scale!=1 else ''}{' zeros' if zero else ''}{f' t0 {t0:g}' if t0 else ''} n {y.size} col {bool(b and b[2])} stages {N[0]} | |y|+1: {MX[0]:.1e} | |y|: {MX[1]:.1e} {nm(WHERE[1]) if MX[1]>1e-12 else ''} | |y|+1e-9: {MX[2]:.1e} | {r} {time.time()-s0:.0f}s",flush=True)
from aquakin.plant import colored
if __name__=='__main__':
    w=sys.argv[1]
    if w=='kinds':
        for c in sys.argv[2:]:
            try: go(c)
            except Exception as e: print(TREE,c,type(e).__name__,str(e)[:200],flush=True)
            jax.clear_caches()
    if w=='opts':
        for k in(dict(rtol=1e-3),dict(rtol=1e-9),dict(order=5),dict(low=True),dict(zero=True),dict(scale=1e-6),dict(t0=1e6)): go('thickener',**k); jax.clear_caches()
