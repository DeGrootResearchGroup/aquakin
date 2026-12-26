"""Events on both versions. Two-tank A->B with an accurate hand solution (scipy with located events).
RIGHT: scipy solve_ivp piecewise, terminal events with the same direction and reset."""
from plants import *; from runner import main, obs
from scipy.integrate import solve_ivp

import os
HERE=os.path.dirname(os.path.abspath(__file__)); m=aquakin.load_model_from_file(os.path.join(HERE,'decay2.yaml'))
def P(tu='d'):
    f={'d':1.,'h':24.}[tu]; p=aquakin.Plant('p',time_unit=tu)
    for n,V in(('t1',50.),('t2',80.)): p.add_unit(aquakin.CSTRUnit(n,m,V,['f'],conditions={'T':293.15}))
    p.add_influent('feed',InfluentExpression(m,Q=f'(100+60*sin(2*pi*t/{f}))/{f}',composition={'A':f'40+30*cos(2*pi*t/{f})'},time_unit=tu),to='t1'); p.connect('t1','t2'); return p
TE=np.linspace(0,3,31); Y0=np.array([20.,0.,5.,0.])
def F(s,y):
    Q=100+60*np.sin(2*np.pi*s); c=40+30*np.cos(2*np.pi*s); return np.array([Q/50*(c-y[0])-2*y[0],-Q/50*y[1]+2*y[0],Q/80*(y[0]-y[2])-2*y[2],Q/80*(y[1]-y[3])+2*y[2]])
def hand(times=(),g=None,d=0,reset_t=None,reset_s=None,n=1):
    """time events at `times` -> reset_t; state event g crossing in direction d -> reset_s"""
    t=0.; y=Y0.copy(); log=[]; out={0.:y.copy()}; stops=sorted(set(times)|{3.})
    for b in stops:
        while t<b-1e-12:
            e=None
            if g is not None:
                e=lambda s,y:g(y); e.terminal=True; e.direction=d
            r=solve_ivp(F,(t,b),y,rtol=1e-11,atol=1e-11,method='DOP853',events=e,dense_output=True,max_step=.01)
            for q in TE:
                if t<q<=r.t[-1]+1e-12: out[round(q,9)]=r.sol(q)
            t=r.t[-1]; y=r.y[:,-1]
            if r.status==1:
                log.append((t,'s')); y=reset_s(y)
                # step off the root so that it is not found again
                z=solve_ivp(F,(t,t+1e-7),y,rtol=1e-11,atol=1e-11); t=z.t[-1]; y=z.y[:,-1]
        if b in times: log.append((b,'t')); y=reset_t(y); 
        for q in TE:
            if abs(q-b)<1e-12: out[round(q,9)]=y.copy()
    return np.array([out[round(q,9)] for q in TE]),log
def go(r,events,H,tu='d',**k):
    p=P(tu); f={'d':1.,'h':24.}[tu]; s=p.solve((0.,3.*f),jnp.asarray(TE*f),y0=jnp.asarray(Y0),events=events(f),rtol=1e-9,**k); r['state']=s.state; r['log']=np.array([a/f for a,_ in s.events_log]); r['names']=[b for _,b in s.events_log]; R,l=H
    d=np.abs(np.asarray(s.state)-R); at=np.isin(np.round(TE,9),np.round([a for a,_ in l],9)); print('n events got',len(s.events_log),'right',len(l),'max|state err| off event times',d[~at].max(),'at event times',d[at].max() if at.any() else 0,'time err',np.abs(np.sort(r['log'])-np.sort([a for a,_ in l])).max() if len(l)==len(s.events_log) and l else None); mb=p.mass_balance(s)['COD']; r['mb']=(mb.inflow,mb.outflow,mb.accumulation)
ad=lambda i,v: (lambda y:y+v*np.eye(4)[i])
def c01_time_dose(r): go(r,lambda f:[aquakin.Event(at_times=[.55*f,1.5*f],apply=lambda t,y,q:y.at[0].add(30.),name='d')],hand((.55,1.5),reset_t=ad(0,30.)))
def c02_up_other_species(r): go(r,lambda f:[aquakin.Event(cond_fn=lambda t,y,q:y[0]-22.,apply=lambda t,y,q:y.at[3].add(5.),direction=1,name='u')],hand(g=lambda y:y[0]-22.,d=1,reset_s=ad(3,5.)))
def c03_down_other_species(r): go(r,lambda f:[aquakin.Event(cond_fn=lambda t,y,q:y[0]-22.,apply=lambda t,y,q:y.at[3].add(5.),direction=-1,name='u')],hand(g=lambda y:y[0]-22.,d=-1,reset_s=ad(3,5.)))
def c04_any_other_species(r): go(r,lambda f:[aquakin.Event(cond_fn=lambda t,y,q:y[2]-9.,apply=lambda t,y,q:y.at[3].add(5.),name='u')],hand(g=lambda y:y[2]-9.,d=0,reset_s=ad(3,5.)))
def c05_down_moves_quantity(r): go(r,lambda f:[aquakin.Event(cond_fn=lambda t,y,q:y[2]-9.,apply=lambda t,y,q:y.at[2].add(4.),direction=-1,name='u')],hand(g=lambda y:y[2]-9.,d=-1,reset_s=ad(2,4.)))
def c06_up_empties(r): go(r,lambda f:[aquakin.Event(cond_fn=lambda t,y,q:y[1]-8.,apply=lambda t,y,q:y.at[1].set(2.),direction=1,name='u')],hand(g=lambda y:y[1]-8.,d=1,reset_s=lambda y:np.array([y[0],2.,y[2],y[3]])))
def c07_mixed(r): go(r,lambda f:[aquakin.Event(at_times=[1.05*f],apply=lambda t,y,q:y.at[0].add(30.),name='d'),aquakin.Event(cond_fn=lambda t,y,q:y[2]-9.,apply=lambda t,y,q:y.at[2].add(4.),direction=-1,name='u')],hand((1.05,),g=lambda y:y[2]-9.,d=-1,reset_t=ad(0,30.),reset_s=ad(2,4.)))
def c08_hour(r): go(r,lambda f:[aquakin.Event(at_times=[1.05*f],apply=lambda t,y,q:y.at[0].add(30.),name='d'),aquakin.Event(cond_fn=lambda t,y,q:y[2]-9.,apply=lambda t,y,q:y.at[2].add(4.),direction=-1,name='u')],hand((1.05,),g=lambda y:y[2]-9.,d=-1,reset_t=ad(0,30.),reset_s=ad(2,4.)),tu='h')
def c09_dose_on_save(r): go(r,lambda f:[aquakin.Event(at_times=[1.*f,2.*f],apply=lambda t,y,q:y.at[0].add(30.),name='d')],hand((1.,2.),reset_t=ad(0,30.)))
def c10_asm1(r):
    m1=mod('asm1'); p=line(m1,InfluentExpression(m1,**VAR)); fl=[(u,e) for u,es in p.state_names().items() for e in es]; i=fl.index(('anoxic','SS')); j=fl.index(('aerobic','SNH'))
    ev=[aquakin.Event(at_times=[.5,1.],apply=lambda t,y,q:y.at[i].add(50.),name='slug'),aquakin.Event(cond_fn=lambda t,y,q:y[j]-3.,apply=lambda t,y,q:y.at[j].add(5.),name='nh',direction=-1)]
    s=p.solve((0.,1.5),jnp.linspace(0,1.5,61),y0=seedmlss(p,m1,SEED),events=ev); r['log']=np.array([a for a,_ in s.events_log]); r['n']=[b for _,b in s.events_log]; obs(p,s,r,'',('effluent','wastage'))
if __name__=='__main__': main([v for k,v in sorted(globals().items()) if k[0]=='c' and k[1:3].isdigit()])
