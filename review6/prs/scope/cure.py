"""Is it the stage test? Same default solve with one more condition on a stage: its equation's residual, over the step, within CUT tolerances of the state."""
import jax,jax.numpy as jnp,optimistix as optx,equinox as eqx,sys
import aquakin.integrate._solver as sv
ON=[False]; CUT=1.0; old=sv.StageChord.terminate; W=[0.,0]
def note(ok,x):
    if ok:
        W[0]=max(W[0],float(x)); W[1]+=float(x)>10
def term(self,fn,y,args,options,state,tags):
    end,res=old(self,fn,y,args,options,state,tags)
    if not(isinstance(args,tuple) and len(args) in(7,8)): return end,res
    r=fn(y,args); r=r[0] if isinstance(r,tuple) else r; dt=args[-1] if len(args)==8 else 1.; Y=args[5] if len(args)==8 else args[4]
    # the root finder's tolerances are 10 times the step's
    x=jnp.max(jnp.abs(dt*r)/(self.atol+self.rtol*jnp.abs(Y)))*10
    good=res==optx.RESULTS.successful
    if ON[0]:
        fail=end&good&~(x<CUT); res=optx.RESULTS.where(fail,optx.RESULTS.nonlinear_divergence,res)
    else: jax.debug.callback(note,end&good,x)
    return end,res
sv.StageChord.terminate=term
