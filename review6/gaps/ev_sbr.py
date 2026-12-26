"""User events on an SBR: at a phase switch, inside a phase, and on a state; the state against scipy (hand-written tank equations);
evaluate/mass_balance with coarse saves, also with time_unit='h', against integrals of the scipy solution. RIGHT = scipy."""
from ev1 import *
P=[('fill',.1),('react',.2),('dec',.1),('idle',.1)]
br=sorted({round(k*.5+o,10) for k in range(4) for o in (0,.1,.3,.4)}|{2.})
def dec(t): return 500. if .3<=((t+1e-12)%.5)<.4 else 0.
def ref2(te,time_ev,state_ev=None):
    y=np.array([0.,0.,100.,0.,0.]); T=sorted(set(br[1:])|set(time_ev)); t=0.; out=np.zeros((len(te),5)); out[np.asarray(te)<=0]=y; log=[]
    for b in T:
        while t<b-1e-12:
            q=dec(.5*(t+b)) if state_ev is None or True else 0
            f=lambda t,y,q=dec((t+1e-9)): [qa(t)[0]/y[2]*(qa(t)[1]-y[0])-2*y[0],qa(t)[0]/y[2]*(1-y[1])+2*y[0],qa(t)[0]-q,q*y[0],q*y[1]]
            ev=None
            if state_ev:
                ev=lambda tt,yy: state_ev[0](tt,yy) if tt>t+1e-9 or state_ev[0](t,y)>1e-7 else -1.*(abs(state_ev[0](t,y))>1e-7) or 1.; ev.terminal=True; ev.direction=1
            s=solve_ivp(f,(t,b),y,method='RK45',rtol=1e-11,atol=1e-10,events=ev,dense_output=True)
            for i,x in enumerate(te):
                if t<x<=s.t[-1]+1e-12: out[i]=s.sol(min(x,s.t[-1]))
            y=s.y[:,-1]; t=s.t[-1]
            if s.status==1: y=state_ev[2](t,y); log.append((t,'S'))
        t=b
        for g in time_ev.get(b,[]): y=g(b,y); log.append((b,'T'))
    return out,log
if __name__=='__main__':
    p=sbr(); s0=p.solve((0.,2.),jnp.asarray(te),rtol=1e-8); RR,rl=ref2(te,{}); print(np.asarray(s0.state).shape); report('sbr no events',s0,te,RR[:,:3],rl)
    E=[Event(at_times=[.1,.35,1.3],apply=add(0,30.),name='dose'),Event(at_times=[.4,.75],apply=add(2,-20.),name='draw')]
    tv={.1:[nadd(0,30.)],.35:[nadd(0,30.)],1.3:[nadd(0,30.)],.4:[nadd(2,-20.)],.75:[nadd(2,-20.)]}
    RR,rl=ref2(te,tv); s=p.solve((0.,2.),jnp.asarray(te),rtol=1e-8,events=E); report('sbr time events',s,te,RR[:,:3],rl)
    S=Event(cond_fn=lambda t,y,q:y[2]-133.,direction=1,apply=mul(0,.5),name='S')
    RR,rl=ref2(te,tv,(lambda t,y:y[2]-133.,1,nmul(0,.5))); s=p.solve((0.,2.),jnp.asarray(te),rtol=1e-8,events=E+[S]); report('sbr time+state events',s,te,RR[:,:3],rl)
    g=np.linspace(0,2,9); R2,_=ref2(g,tv,(lambda t,y:y[2]-133.,1,nmul(0,.5))); loadA=R2[-1,3]/2; loadB=R2[-1,4]/2
    st=aquakin.EvaluationSettings(channels=('A','B')) 
    for n,s in (('coarse d',p.solve((0.,2.),jnp.asarray(g),rtol=1e-8,events=E+[S])),('coarse h',p.solve((0.,48.),jnp.asarray(g*24),rtol=1e-8,time_unit='h',events=[Event(at_times=[24*x for x in e.at_times],apply=e.apply,name=e.name) for e in E]+[Event(cond_fn=S.cond_fn,direction=1,apply=S.apply,name='S')]))):
        e=p.evaluate(s,settings=st).effluent; print(n,'load A,B GOT',e['A']['load']*1000,e['B']['load']*1000,'RIGHT',loadA,loadB)
        mb=p.mass_balance(s).components['COD']; print('   mb in/out GOT',mb.inflow,mb.outflow,'RIGHT out',R2[-1,3]+R2[-1,4], 'in',np.trapezoid([qa(x)[0]*(qa(x)[1]+1) for x in np.linspace(0,2,20001)],np.linspace(0,2,20001)))
    try: s=p.solve((0.,2.),jnp.asarray(g),rtol=1e-8,events=E+[S],balance=True); mb=p.mass_balance(s).components['COD']; print('   balance=True in/out',mb.inflow,mb.outflow)
    except TypeError as e: print(e)
