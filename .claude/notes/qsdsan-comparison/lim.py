import json,numpy as np,warnings; warnings.filterwarnings('ignore')
import re; src=open('aq_dyn.py').read().split("worst=[]")[0]
import sys; sys.argv=['x','batch_asm2db']; exec(src)
from scipy.integrate import solve_ivp
import jax; pj=jnp.asarray(p); S=jnp.asarray(st); cond=m.default_conditions().fields
f=jax.jit(lambda y:S.T@m.rates(y,pj,cond,0))
r=solve_ivp(lambda t,y:np.asarray(f(jnp.asarray(y))),(0,1),np.asarray(vec(B)),t_eval=q['t'],method='LSODA',rtol=1e-10,atol=1e-11)
A=r.y.T; 
print('without the positivity limiter, worst', max((np.abs(A[:,m.species_index[k]]*(1e3 if k=='SALK' else 1)-Q[:,q['ids'].index(qk)]/(12 if k=='SALK' else 1)).max()/max(np.abs(Q[:,q['ids'].index(qk)]).max()/(12 if k=='SALK' else 1),1e-6),k) for k,qk in SP.items()))
