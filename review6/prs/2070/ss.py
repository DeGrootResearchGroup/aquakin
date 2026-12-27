"""Steady solvers from starts with zeros. Compare trees; RIGHT for the trap tank: scipy to 1e5 d."""
import sys,warnings; warnings.simplefilter("ignore")
import numpy as np, jax, jax.numpy as jnp, aquakin, time
from aquakin import *; from aquakin.plant import *; from scipy.integrate import solve_ivp
from trapm import *
print(aquakin.__file__); m=model(); V=1000.;Q=200.
np.set_printoptions(precision=5,suppress=False,linewidth=220)
def trap(X=0.,X2=0.):
    P=Plant("t",time_unit="d"); P.add_unit(CSTRUnit("tank",m,volume=V,input_port_names=["in"],conditions={"T":293.15}))
    P.add_influent("feed",InfluentSeries.constant(m,{"S":100.,"A":10.,"B":8.,"X":X,"X2":X2},Q=Q),to="tank.in"); return P
def run(P,y0,idx,**k):
    out=[]
    for nm,f in (("ss",lambda:P.steady_state(y0=y0,fallback=False,**k)),("ssc",lambda:P.steady_state(y0=y0,fallback=False,colored_jacobian=True,**k)),("ssfb",lambda:P.steady_state(y0=y0)),("rtss",lambda:P.run_to_steady_state(y0=y0)),("rtss dyn",lambda:P.run_to_steady_state(y0=y0,criterion="time_derivative") )):
        try: q=f(); out.append((nm,np.round(np.asarray(q.state)[idx],5),bool(q.converged),getattr(q,"iterations",None)))
        except Exception as e: out.append((nm,type(e).__name__,str(e)[:90]))
    for o in out: print("   ",*o)
for X,X2 in ((0,0),(1e-9,0),(.01,1e-6)):
    f=np.array([100.,X,X2,10.,8.,0,0,0,0]); s=solve_ivp(lambda t,z:Q/V*(f-z)+rates(z),(0,3e4),np.zeros(9),"BDF",rtol=1e-9,atol=1e-14)
    print("trap feed X",X,"X2",X2,"RIGHT",s.y[:,-1]); P=trap(X,X2); run(P,jnp.zeros(9),slice(None))
import importlib
from models import tank
sys.path.insert(0,"."); 
a=load_model("asm1"); P=Plant("tank",time_unit="d"); P.add_unit(CSTRUnit("tank",a,volume=4000.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(kla=100.,do_sat=8.)))
F=dict(SI=30.,SS=60.,XS=200.,SNH=30.,XB_H=5.,SALK=7.)
P.add_influent("feed",InfluentSeries.constant(a,F,Q=1000.),to="tank.in"); d=P.initial_state(); A=a.species_index["XB_A"]; ix=[A,a.species_index["XB_H"],a.species_index["SNH"]]
for lab,y0 in (("all zero",0*d),("default",d),("XB_A=0",d.at[A].set(0.)),("XB_A=1e-12",d.at[A].set(1e-12)),("XB_A=1e-30",d.at[A].set(1e-30))):
    print("asm1",lab,"[XB_A XB_H SNH]"); run(P,y0,jnp.array(ix))
