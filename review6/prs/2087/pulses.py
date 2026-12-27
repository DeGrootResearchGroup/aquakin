"""One mixed tank (tracer SI), feed on for the first fraction f of each period P. RIGHT: closed form of dC/dt=D(Cin-C), piecewise. Reports time and steps, and whether a short period still solves."""
import warnings; warnings.simplefilter('ignore')
import aquakin,jax.numpy as jnp,numpy as np,time,sys,os
from aquakin import *; from aquakin.plant import *
A=load_model('asm1'); print(aquakin.__file__); i=A.species_index['SI']
def right(T,P,f,D,Cin):
    c=0.; n=int(np.floor(T/P+1e-9)); a=np.exp(-D*f*P); b=np.exp(-D*(1-f)*P)
    # after n whole periods
    r=a*b; k=Cin*(1-a)*b; c=k*(1-r**n)/(1-r); s=T-n*P; on=min(s,f*P); c=Cin+(c-Cin)*np.exp(-D*on); return c*np.exp(-D*max(s-f*P,0))
def go(P,f,T,V=1000.,Q=1000.,**k):
    p=Plant('w',time_unit='d'); p.add_unit(CSTRUnit('a',A,volume=V,input_port_names=['in'],conditions={'T':293.15}))
    p.add_influent('feed',InfluentExpression(A,Q=Q,composition={'SI':f"100*step({f}*{P}-mod(t,{P}))"}),to='a.in')
    p0=p.initial_state().at[i].set(0.); t0=time.time()
    try: s=p.solve((0.,T),t_eval=jnp.array([0.,T]),y0=p0,**k); r=float(s.state[-1,i]); st=getattr(s,'stats',None)
    except Exception as e: r=type(e).__name__+' '+str(e)[:160]; st=None
    print(os.environ['TREE'],f'P={P:.5g} on={f} T={T}',k,'got',r,'right',right(T,P,f,Q/V,100.),f'{time.time()-t0:.1f}s',({a:int(b) for a,b in st.items() if 'num' in a} if isinstance(st,dict) else ''),flush=True)
for P,f,T in ((1.,.1,30.),(1.,.01,100.),(1/24,.5,30.),(1/144,.5,100.),(1/1440,.5,30.),(7.,.2,365.),(1.,.1,30.5)): go(P,f,T)
go(1.,.1,30.,integrator=IntegratorConfig(order=5)); go(1.,.1,30.,integrator=IntegratorConfig(forward_fast=True))
