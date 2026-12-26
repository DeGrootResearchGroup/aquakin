"""Reach #2111's branch: A follows a rising B at rate k. RIGHT: A = ct+B0-c/k+(A0-B0+c/k)exp(-kt). E: dE/dt=q(A-E^2), checked by SciPy."""
import counter
from common import *
from counter import report,F
import numpy as np
from scipy.integrate import solve_ivp
m=load_model_from_file("ramp.yaml"); c=m.default_conditions(); nm=list(m.parameters)
for rt,at in((1e-6,None),(1e-7,1e-12)):
  for per in(False,True):
   for useE in((False,True) if not per else (False,)):
    R=BatchReactor(m,c,settings=SolverSettings(rtol=rt,atol=at,integrator=IntegratorConfig(max_steps=1500,persistent_newton=per)))
    g=np.random.default_rng(2); fail=0; EA=[]; EE=[]; st=0
    for i in range(16 if not useE else 8):
        c0=10**g.uniform(-3,6); k=10**g.uniform(0,12); q=10**g.uniform(0,8) if useE else 0.; T=10**g.uniform(-1,2); B0,A0=[(0.,0.),(1e8,1.),(1e-8,1e5),(5.,5.)][i%4]
        p=np.zeros(3)
        for n,v in(("c0",c0),("k",k),("q",q)): p[[x.endswith(n) for x in nm]]=v
        STEPS.clear()
        try: y=np.asarray(R.solve(jnp.asarray([A0,B0,0.]),(0.,T),params=jnp.asarray(p)).C[-1]); jax.effects_barrier(); st+=STEPS[-1][0]
        except Exception as ex: fail+=1; print("   fail",type(ex).__name__,f"c0={c0:.2g} k={k:.2g} T={T:.2g} B0={B0} A0={A0}",flush=True); continue
        A=c0*T+B0-c0/k+(A0-B0+c0/k)*np.exp(-k*T); sc=np.max(np.asarray(R.atol))+rt*abs(A); EA.append(abs(y[0]-A)/sc)
        if useE:
            f=lambda t,e:q*((c0*t+B0-c0/k+(A0-B0+c0/k)*np.exp(-min(k*t,700)))-e*e)
            s=solve_ivp(f,(0,T),[0.],method="Radau",jac=lambda t,e:np.array([[-2*q*e[0]]]),rtol=1e-11,atol=1e-13); EE.append(abs(y[2]-s.y[0,-1])/(np.max(np.asarray(R.atol))+rt*abs(s.y[0,-1])))
    print(f"ramp rtol {rt:g} pers={per} E={useE}: fail {fail} steps {st} worst err (tolerances) A {max(EA,default=-1):.3g} E {max(EE,default=-1):.3g}"); report("ramp")
