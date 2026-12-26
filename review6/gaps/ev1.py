"""Events on plants against an independent scipy integration split at the events (RIGHT), written by hand from the plant's equations."""
import sys
from gp import *
from scipy.integrate import solve_ivp
from aquakin import Event
print(aquakin.__file__)
def qa(t): return 100+30*np.sin(2*np.pi*t),50+20*np.sin(2*np.pi*t)
R=150.
def f_t(t,y):
    A1,B1,A2,B2=y;Q,Ai=qa(t); r1=2*A1;r2=2*A2;q=Q+R
    return [(Q*Ai+R*A2)/40-q*A1/40-r1,(Q*1+R*B2)/40-q*B1/40+r1,q/60*(A1-A2)-r2,q/60*(B1-B2)+r2]
def ref(f,y0,te,t1,time_ev,state_ev):
    """time_ev: {t:[fn]}, state_ev: (cond,dir,fn)"""
    t=0.;y=np.array(y0,float);out={}; log=[]; T=sorted(time_ev)
    if 0. in time_ev:
        out[0.]=y.copy()
        for g in time_ev[0.]: y=g(0.,y)
    while t<t1-1e-12:
        nx=min([s for s in T if s>t+1e-12]+[t1]); ev=None
        if state_ev:
            ev=lambda tt,yy: state_ev[0](tt,yy) if tt>t+1e-9 or state_ev[0](t,y)>1e-7 else -1.*(abs(state_ev[0](t,y))>1e-7) or 1.
            ev.terminal=True; ev.direction=state_ev[1]
        s=solve_ivp(f,(t,nx),y,method='LSODA',rtol=1e-11,atol=1e-11,events=ev,dense_output=True)
        te_=s.t[-1]
        for x in te:
            if t<x<=te_+1e-12: out[x]=s.sol(min(x,te_))
        y=s.y[:,-1]; 
        if s.status==1: y=state_ev[2](te_,y); log.append((te_,'S'))
        for x in T:
            if abs(x-te_)<1e-10:
                for g in time_ev[x]: y=g(x,y); log.append((x,'T'))
        t=te_
    return np.array([out.get(x,np.array(y0,float)) for x in te]),log
def report(n,sol,te,RR,rl,off=0,tol=2e-4):
    g=np.asarray(sol.state)[:,:RR.shape[1]]; d=np.abs(g-RR).max(1)/np.abs(RR).max(); i=d.argmax(); print(n,'OK' if d.max()<tol else '***DIFF',f'{d.max():.1e} at t={te[i]:.4g}',g[i] if d.max()>=tol else ''); print('   log',[(round(float(a),6),b) for a,b in (sol.events_log or [])],'\n   ref',[(round(a,6),b) for a,b in rl])
    if d.max()>=tol: print('    RIGHT',RR[i])
te=np.array([0.,.25,.4999,.5,.5001,.75,1.,1.00001,1.3,2.])
add=lambda i,x:(lambda t,y,p: y.at[i].add(x)); mul=lambda i,x:(lambda t,y,p: y.at[i].multiply(x))
nadd=lambda i,x:(lambda t,y: y+x*np.eye(len(y))[i]); nmul=lambda i,x:(lambda t,y: y*(1+(x-1)*np.eye(len(y))[i]))
def main():
    kw=dict(t_span=(0.,2.),t_eval=jnp.asarray(te),rtol=1e-8)
    p=tanks()
    E=[Event(at_times=[0.,.5,1.],apply=add(0,20.),name='dose'),Event(at_times=[.5],apply=mul(0,2.),name='x2'),Event(at_times=[2.],apply=mul(0,0.),name='end')]
    tev={0.:[nadd(0,20.)],.5:[nadd(0,20.),nmul(0,2.)],1.:[nadd(0,20.)]}
    RR,rl=ref(f_t,[0,0,0,0],te,2.,tev,None); s=p.solve(events=E,**kw); report('tanks time events',s,te,RR,rl)
    # hour clock for the solve
    te_h=te*24
    Eh=[Event(at_times=[x*24 for x in ev.at_times],apply=ev.apply,name=ev.name) for ev in E]
    s=p.solve((0.,48.),jnp.asarray(te_h),rtol=1e-8,events=Eh,time_unit='h'); report('tanks, time_unit=h',s,te,RR,rl)
    # state event
    S=Event(cond_fn=lambda t,y,q: y[0]-22.,direction=1,apply=mul(0,.5),name='S')
    RR,rl=ref(f_t,[0,0,0,0],te,2.,tev,(lambda t,y:y[0]-22.,1,nmul(0,.5))); s=p.solve(events=E+[S],**kw); report('tanks state+time',s,te,RR,rl)
    # state event at exactly the time of a time event: cond = t-.5 (state), dose resets
    S=Event(cond_fn=lambda t,y,q: t-.5,direction=1,apply=mul(2,3.),name='S')
    tev2={0.:[nadd(0,20.)],.5:[nmul(2,3.),nadd(0,20.),nmul(0,2.)],1.:[nadd(0,20.)]}
    RR,rl=ref(f_t,[0,0,0,0],te,2.,tev2,None); s=p.solve(events=E+[S],**kw); report('state event at a time event',s,te,RR,rl)
    try:
        b=p.solve(events=E,balance=True,**kw); report('balance=True',b,te,*ref(f_t,[0,0,0,0],te,2.,tev,None)); m1=p.mass_balance(b).components['COD']; m2=p.mass_balance(p.solve((0.,2.),jnp.linspace(0,2,2001),events=E,rtol=1e-8)).components['COD']; print('  mb solve',m1.inflow,m1.outflow,m1.accumulation,m1.imbalance,m1.notes,'\n  mb fine saved',m2.inflow,m2.outflow,m2.accumulation,m2.imbalance,'\n  dosed by events (20*40*3 + doubling)',2400)
    except TypeError as e: print('no balance',e)
if __name__=='__main__': main()
