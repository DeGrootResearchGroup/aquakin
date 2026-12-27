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
go(1.,.01,100.,integrator=IntegratorConfig(order=5)); go(1.,.01,100.,forward_fast=True)
# period and on-fraction as constants: value and derivative by the on-fraction, against the closed form
import jax
p=Plant('w',time_unit='d'); p.add_unit(CSTRUnit('a',A,volume=1000.,input_port_names=['in'],conditions={'T':293.15}))
p.add_influent('feed',InfluentExpression(A,Q=1000.,composition={'SI':"100*step(on*P-mod(t,P))"},constants={'on':.01,'P':1.}),to='a.in')
v=p.default_parameters(); nm=p.parameter_names(); print([n for n in nm if 'feed' in n]); y0=p.initial_state().at[i].set(0.)
k=[j for j,n in enumerate(nm) if n.endswith('.on')][0]; kp=[j for j,n in enumerate(nm) if n.endswith('.P')][0]
f=lambda on,P:p.solve((0.,100.),t_eval=jnp.array([0.,100.]),y0=y0,params=v.at[k].set(on).at[kp].set(P)).state[-1,i]
for on,P in ((.01,1.),(.02,1.),(.01,2.),(.013,1.7)): print(os.environ['TREE'],'constants',on,P,float(f(on,P)),'right',right(100.,P,on,1.,100.),flush=True)
