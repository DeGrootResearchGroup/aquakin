"""Patch a counter into StageChord.terminate (not in the tree): how often the new branch decides, and the true error left there."""
import jax,jax.numpy as jnp,numpy as np,aquakin.integrate._solver as sv
from jax.flatten_util import ravel_pytree
F=[]; CHECK=[True]
def note(f,e,rate,h):
    f=np.asarray(f).reshape(-1)
    for a,b,c in zip(f,np.asarray(e).reshape(-1),np.asarray(rate).reshape(-1)):
        if a: F.append((float(b),float(c)))
old=sv.StageChord.terminate
def terminate(self,fn,y,args,options,state,tags):
    out=old(self,fn,y,args,options,state,tags)
    rate=state.diffsize/state.diffsize_prev; rem=state.diffsize*rate/jnp.abs(1-rate)
    moved=[jnp.any(a+b!=a) for a,b in zip(jax.tree.leaves(y),jax.tree.leaves(state.diff))]
    ab=~jnp.any(jnp.asarray(moved))
    fire=(state.step>=2)&ab&~sv._chord_small(state.diffsize)&~(rem<self.kappa)
    def g(v):
        r=fn(un(v),args); r=r[0] if isinstance(r,tuple) and len(r)==2 else r
        return ravel_pytree(r)[0]
    v,un=ravel_pytree(y)
    # error of the accepted stage by a fresh Newton correction (Jacobian AT the iterate, not the step's old one)
    if CHECK[0]:
        e=jax.lax.cond(fire,lambda:jnp.max(jnp.abs(jnp.linalg.solve(jax.jacfwd(g)(v),g(v)))/ravel_pytree(jax.tree.map(lambda a:self.atol+self.rtol*jnp.abs(a),y))[0]),lambda:0.*v[0])
    else: e=0.*v[0]
    jax.debug.callback(note,fire,e,rate,0)
    return out
sv.StageChord.terminate=terminate
def report(l):
    jax.effects_barrier(); n=len(F); w=max([a for a,b in F],default=0.); print(f"    branch decided {n} stages ({l}); worst true stage error {w:.3g} stage tolerances; ratios {sorted(set(round(b,6) for a,b in F))[:5]}",flush=True); F.clear(); return n,w
