"""A user's translator whose digester_pH has no default: `def translate(self, C, digester_pH)`. The plant passes digester_pH=None, so it is valid. RIGHT: default solve = dense solve."""
import re
src=open('mytrans.py').read(); exec(src[:src.index('XS,XI,SF,XH=')])
class U(T):
    def translate(s,C_source,digester_pH): return base(C_source)
exec(src[src.index('def plant(t)'):src.index('rng=')])
for lab,ic in dict(default=IntegratorConfig(),dense=IntegratorConfig(colored_jacobian=False)).items():
    try: print(TREE,lab,float(plant(U(None)).solve((0.,2.),t_eval=jnp.array([0.,2.]),integrator=ic).state[-1].sum()),flush=True)
    except Exception as e: print(TREE,lab,type(e).__name__,str(e).splitlines()[0][:160],flush=True)
