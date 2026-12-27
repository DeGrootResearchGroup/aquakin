"""what the tracer runs: a host callback whose inputs are known constants, inside a branch that is never taken"""
import jax,jax.numpy as jnp; from aquakin.core.jacobian_pattern import jacobian_pattern
def boom(): raise RuntimeError('the untaken branch was run')
import numpy as np
f=lambda x:jax.lax.cond(x[0]>1e9,lambda x:x*jax.pure_callback(lambda k:boom(),jax.ShapeDtypeStruct((),x.dtype),jnp.asarray(1.)),lambda x:x,x)
print('value',f(jnp.ones(3)))
try: print(jacobian_pattern(f,jnp.ones(3)).pattern)
except Exception as e: print('jacobian_pattern:',type(e).__name__,[l for l in str(e).splitlines() if 'untaken' in l][:1])
