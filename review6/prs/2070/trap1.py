"""Feeds that start later; states from products, squares, square roots, thresholds of absent ones; a dose at a set time. RIGHT: scipy Radau 1e-11, restarted at each switch."""
import sys,warnings; warnings.simplefilter("ignore")
import numpy as np, jax, jax.numpy as jnp, aquakin
from aquakin import *; from aquakin.plant import *; from scipy.integrate import solve_ivp
from trapm import *
print(aquakin.__file__); m=model(); V=1000.;Q=200.
feed=lambda t:np.array([100.,0,1. if 200<=t<200.5 else 0,10. if t>=50 else 0,8. if t>=80 else 0,0,0,0,0])
te=[0,49,50.01,50.5,52,60,79,80.2,81,90,119,121,125,130,140,180,201,210,250,400]
def ref():
    y=np.zeros(9); out=[]; b=[0,50,80,120,200,200.5,400]
    for a,c in zip(b,b[1:]):
        if a==120: y=y.copy(); y[1]+=1e-3
        f=feed((a+c)/2); ts=[t for t in te if a<=t<c or t==c==400]
        s=solve_ivp(lambda t,z:Q/V*(f-z)+rates(z),(a,c),y,"Radau",t_eval=sorted(set(ts+[c])),rtol=1e-10,atol=1e-13); 
        out+=[s.y[:,list(s.t).index(t)] for t in ts]; y=s.y[:,-1]
    return np.array(out)
r=ref()
P=Plant("t",time_unit="d"); P.add_unit(CSTRUnit("tank",m,volume=V,input_port_names=["in"],conditions={"T":293.15}))
P.add_influent("feed",InfluentExpression(m,Q=Q,composition={"S":100.,"A":"10*step(t-50)","B":"8*step(t-80)","X2":"step(t-200)-step(t-200.5)"},time_unit="d"),to="tank.in")
y0=jnp.zeros_like(P.initial_state()); ev=[Event(at_times=[120.],apply=lambda t,y,p:y.at[1].add(1e-3),name="seed")]
np.set_printoptions(precision=5,suppress=True,linewidth=200)
if len(sys.argv)>1: print("ref end",r[-1],"C at 60",r[5])
for k,o in {"default":{}, "o5":dict(integrator=IntegratorConfig(order=5)),"col":dict(integrator=IntegratorConfig(colored_jacobian=True)),"dense":dict(integrator=IntegratorConfig(colored_jacobian=False)),"pers":dict(integrator=IntegratorConfig(persistent_newton=True)),"ff":dict(forward_fast=True),"fm10":dict(integrator=IntegratorConfig(factormax=10.))}.items():
    for rt in (1e-4,1e-6,1e-8):
        try:
            y=np.asarray(P.solve((0.,400.),y0=y0,t_eval=jnp.array(te,float),rtol=rt,events=None if k=="ff" else ev,**o).state)
            n=10 if k!="ff" else 11; e=np.abs(y-r)/(1e-2+np.abs(r)); 
            if k=="ff": e=e[:11]
            i=np.unravel_index(e.argmax(),e.shape); print(f"{k} {rt:.0e} worst rel err {e.max():.2e} at t={te[i[0]]} {sp[i[1]]} got {y[i]:.6g} right {r[i]:.6g}; X before seed {np.abs(y[:11,1]).max():.1g}; end X {y[-1,1]:.5g}/{r[-1,1]:.5g}")
        except Exception as ex: print(k,rt,type(ex).__name__,str(ex)[:200])
