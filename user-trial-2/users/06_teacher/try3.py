import time
from try1 import *
import numpy as np
from scipy.integrate import solve_ivp
print(model.temperature_corrections)
p=build(8.,20.)
par=lambda SRT,T: p.parameter_values({"waste.was":500./SRT,"tank.T":T+273.15})
def cross(t,S,lim=10.):
    i=np.argmax(S>lim); return np.nan if S.max()<=lim else t[i-1]+(lim-S[i-1])/(S[i]-S[i-1])*(t[i]-t[i-1])
t_eval=jnp.linspace(0,100,1001)
for a,b,T in [(8,4,10),(7,3.5,10),(8,4,15),(8,4,20),(4.8,2.4,15),(3,1.5,20),(9,4.5,10),(6,3,10)]:
    t=time.time(); ss=p.steady_state(par(a,T)); 
    r=[]
    for kw in ({},{"rtol":1e-9}):
        sol=p.solve(t_span=(0.,100.),t_eval=t_eval,y0=ss.state,params=par(b,T),**kw)
        e=sol.stream("effluent"); S=np.asarray(e.C_named("SNH")); r.append(cross(np.asarray(sol.t),S))
    O=np.asarray(sol.C_named("tank","SO")); Xt=np.asarray(sol.C_named("tank","XB_A"))
    # nitrifier-only hand ODE with ammonia supply N(t)=S_end + 
    th=1.10757**(T-20.); n0=p.named_state(ss.state)["tank"]; Nsup=n0["SNH"]+4.25267*(1/a+.05*th)*n0["XB_A"]*0.5
    def f(t,y):
        X,s=y; mu=.8*th*s/(1+s)*2/2.4; return [(mu-.05*th-1/b)*X, (Nsup-s)/.5-4.25267*mu*X]
    h=solve_ivp(f,(0,100),[n0["XB_A"],n0["SNH"]],method="LSODA",rtol=1e-9,atol=1e-9,t_eval=np.linspace(0,100,1001))
    print(a,"->",b,T,"S0 %.3f"%S[0],"tcross",r,"simple ODE",cross(h.t,h.y[1]),"S(5,10,20,40,100)",S[[50,100,200,400,1000]].round(2),"O",O.min(),O.max(),"%.1fs"%(time.time()-t))
