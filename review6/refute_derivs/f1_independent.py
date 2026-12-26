"""Finding 1 by a second route: scipy event-located integration (each branch smooth), no aquakin; FD, and the saltation factor f+/f-."""
import numpy as np; from scipy.integrate import solve_ivp
def A(k,A0=3.,Ain=1.,sp=1.5,T=15.,salt=False):
    on=lambda t,y:[.1*(Ain-y[0])-k*y[0]+.05*(4-y[0])]; off=lambda t,y:[.1*(Ain-y[0])-k*y[0]]
    ev=lambda t,y:y[0]-sp
    ev.terminal=True; s=solve_ivp(on,(0,T),[A0],events=ev,rtol=1e-12,atol=1e-14); ts=s.t[-1]
    return solve_ivp(off,(ts,T),[sp],rtol=1e-12,atol=1e-14).y[0,-1],ts,off(0,[sp])[0]/on(0,[sp])[0]
h=1e-4; a,ts,f=A(.1); print("A(15)",a,"ts",ts,"f+/f-",f)
d=(A(.1+h)[0]-A(.1-h)[0])/2/h; print("dA/dk",d,"dA/dA0",(A(.1,3+h)[0]-A(.1,3-h)[0])/2/h,"dA/dAin",(A(.1,Ain=1+h)[0]-A(.1,Ain=1-h)[0])/2/h)
# variational equation without / with the jump factor
S=solve_ivp(lambda t,y:[.1-(.2+.05)*y[0]+.2,-y[0]-.25*y[1]],(0,ts),[3.,0],rtol=1e-11,atol=1e-13).y[1,-1]
for g in (1.,f): print("jump factor",g,"dA/dk",solve_ivp(lambda t,y:[.1-.2*y[0],-y[0]-.2*y[1]],(ts,15),[1.5,S*g],rtol=1e-11,atol=1e-13).y[1,-1])
