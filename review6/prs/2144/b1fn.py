from common import *
from scipy.integrate import solve_ivp
def ref(m,p,C0,T,te):
    fl=m.default_conditions().fields; f=jax.jit(lambda y:m.dCdt(y,p,fl,0)); J=jax.jit(jax.jacfwd(lambda y:m.dCdt(y,p,fl,0)))
    s=solve_ivp(lambda t,y:np.asarray(f(y)),(0,T),C0,method="Radau",jac=lambda t,y:np.asarray(J(y)),t_eval=te,rtol=1e-12,atol=1e-16); return s.y.T
