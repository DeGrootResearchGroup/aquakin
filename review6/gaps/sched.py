"""PiecewiseConstantSchedule (Takacs underflow) and RecordedSignal (recycle pump) against scipy / closed form; derivatives by k against central differences of the reference. RIGHT: scipy split at breaks from hand-written equations."""
import sys
from gp import *
from scipy.integrate import solve_ivp
print(aquakin.__file__)
Y3=Y.replace('decay2','decay3').replace('conditions:','  - {name: X, description: x, units: g_COD/m3, default_concentration: 0.0, composition: {COD: 1.0}, phase: particulate}\nconditions:')
def mk(tu):
    s=Y3 if tu=='d' else Y3.replace('value: 2.0, units: "d-1"',f'value: {2/24}, units: "h-1"').replace('decay3','decay3h')
    f=pathlib.Path(__file__).parent/f'decay3{tu}.yaml'; f.write_text(s); return aquakin.load_model_from_file(str(f))
BR=[.3,.305,.7]; VA=[100.,900.,50.,200.]
def refA(te,k=2.,sig=None):
    t=0.;y=np.zeros(1);out=np.zeros(len(te))
    for a,b,q in zip([0.]+BR,BR+[2.],VA):
        s=solve_ivp(lambda t,y:[q/50*(50-y[0])-k*y[0]],(a,b),y,rtol=1e-11,atol=1e-12,dense_output=True)
        for i,x in enumerate(te):
            if a<x<=b: out[i]=s.sol(x)[0]
        y=s.y[:,-1]
    return out
te=np.array([.2,.3,.305,.31,.5,.7,1.,2.])
def sched(tu):
    c={'d':1.,'h':24.}[tu]; mm=mk(tu)
    p=aquakin.Plant('s',time_unit=tu)
    p.add_unit(TakacsClarifier('cl',mm,1000.,4.,particulate_species=['X'],underflow_Q=PiecewiseConstantSchedule([b*c for b in BR],[v/c for v in VA])))
    p.add_unit(aquakin.CSTRUnit('t1',mm,50.,['in'],conditions={'T':293.15}))
    p.add_influent('feed',mm.influent({'A':50.,'X':100.},Q=1000./c),to='cl.feed' if 'feed' in p.units['cl'].input_ports else 'cl.'+p.units['cl'].input_ports[0]); p.connect('cl.underflow','t1.in'); return p,mm,c
KT=np.array([0.,.1,.1001,.6,1.]); KV=np.array([50.,50.,400.,400.,0.])
def rec_ref(te,k=2.):
    def f(t,y):
        A1,A2=y; Q,Ai=100+30*np.sin(2*np.pi*t),50+20*np.sin(2*np.pi*t); R=np.interp(t,KT,KV); return [(Q*Ai+R*A2-(Q+R)*A1)/40-k*A1,(Q+R)/60*(A1-A2)-k*A2]
    y=np.zeros(2);out=np.zeros((len(te),2)); g=list(KT)+[2.]
    for a,b in zip(g[:-1],g[1:]):
        s=solve_ivp(f,(a,b),y,rtol=1e-11,atol=1e-12,dense_output=True)
        for i,x in enumerate(te):
            if a<x<=b: out[i]=s.sol(x)
        y=s.y[:,-1]
    return out
def rec(ru):
    p=aquakin.Plant('r',time_unit='d')
    p.add_unit(aquakin.CSTRUnit('t1',m,40.,['feed','rec'],conditions={'T':293.15})); p.add_unit(aquakin.CSTRUnit('t2',m,60.,['in'],conditions={'T':293.15}))
    kw={} if ru is None else {'time_unit':ru}; p.add_unit(RecordedSignal('log',signal_name='rq',record=SignalRecord(KT*(24. if ru=='h' else 1.),KV,**kw)))
    p.add_unit(SetpointSplitter('sp',m,{},remainder_port='out',flow_signals={'rec':'rq'}))
    p.add_influent('feed',VAR,to='t1.feed'); p.connect('t1','t2'); p.connect('t2','sp'); p.connect('sp.rec','t1.rec'); return p
def chk(n,g,r,tol): g,r=np.asarray(g),np.asarray(r); d=np.abs(g-r).max()/np.abs(r).max(); print(n,'OK' if d<tol else '***DIFF',f'{d:.1e}','' if d<tol else f'GOT {g} RIGHT {r}')
def grads(n,p,kn,idx,te_n,span,rg,c):
    q=p.default_parameters(); i=p.parameter_names().index(kn)
    from aquakin.plant import PlantSensitivitySettings as PS
    r=p.solve_sensitivity(q,[kn],t_span=span,t_eval=jnp.asarray(te_n),settings=PS(rtol=1e-8)); S=r[2]; chk(n+' forward dk',(np.asarray(S)[:,idx,0] if np.asarray(S).ndim==3 else np.asarray(S)[:,idx])/c,rg,2e-3)
    J=jax.jacrev(lambda k: p.solve(span,jnp.asarray(te_n),params=q.at[i].set(k),rtol=1e-8).state[:,idx])(q[i]); chk(n+' reverse dk',np.asarray(J)/c,rg,2e-3)
if __name__=='__main__':
    h=1e-3; gA=(refA(te,2+h)-refA(te,2-h))/(2*h); gR=(rec_ref(te,2+h)-rec_ref(te,2-h))/(2*h)
    for tu in 'dh':
        p,mm,c=sched(tu); s=p.solve((0.,2.*c),jnp.asarray(te*c),rtol=1e-8); chk('schedule '+tu,s.C_named('t1','A') if not hasattr(s,'unit_state') else s.unit_state('t1')[:,0],refA(te),1e-5); s2=p.solve((0.,2.*c),jnp.asarray(te*c)); chk('  default tol',s2.unit_state('t1')[:,0],refA(te),1e-4)
        idx=p._state_layout['t1'][0]
        try: grads('schedule '+tu,p,mm.name+'.r1.k',idx,te*c,(0.,2.*c),gA,c)
        except Exception as e: print('EXC',type(e).__name__,str(e)[:300])
    for ru in (None,'d','h'):
        try: p=rec(ru)
        except TypeError as e: print(e); continue
        s=p.solve((0.,2.),jnp.asarray(te),rtol=1e-8); chk(f'record {ru}',s.state[:,[0,2]],rec_ref(te),1e-5)
        if ru!='d': grads(f'record {ru}',p,'decay2.r1.k',2,te,(0.,2.),gR[:,1],1.)
