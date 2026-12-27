import warnings; warnings.simplefilter('ignore')
import os,aquakin,jax,jax.numpy as jnp,numpy as np
from aquakin.plant import *; from aquakin import *
src=open('mine.py').read(); exec(src[src.index("T=os.environ"):src.index("for t in ((")])
p=three(.3,.3); y0=p.initial_state()*0.; v=p.default_parameters(); a,b=p.parameter_index('split.a'),p.parameter_index('split.b')
def C(z,k='tb.out'): return p.stream(p.solve((0.,2.),t_eval=te,params=z,y0=y0,rtol=1e-8,atol=1e-10),k).C_named('SI')[-1]
for x in (0.,1e-12,1e-6,1e-3,.1):
    z=v.at[a].set(.75).at[b].set(x); h=1e-6
    print(T,'b',x,'C',float(C(z)),'grad',float(jax.grad(C)(z)[b]),'difference',float((C(z.at[b].add(h))-C(z))/h),'by hand',100*np.exp(-2*x)*2,flush=True)
