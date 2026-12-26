import re
src=open("/tmp/claude-0/s/258095737608/scratchpad/r6/derivs/ifas_steady_sensitivity_nan.py").read()
import sys; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/derivs")
patch='''
from aquakin.integrate.steady import release_held_states as R
import aquakin.plant.sensitivity as SM
oj=jax.jacfwd
class JX:
    def __getattr__(s,k): return getattr(jax,k)
    def jacfwd(s,f,**k):
        g=oj(f,**k)
        def h(x):
            J=g(x)
            return R(J,f(x))[0] if J.ndim==2 and J.shape[0]==J.shape[1] else J
        return h
SM.jax=JX()
'''
exec(src.replace('a=aquakin.load_model("asm1")',patch+'a=aquakin.load_model("asm1")').split("for h in")[0])
