"""A -> B -> C, A and B measured, against SciPy minimization of the same objective in closed form."""
import warnings,tempfile,sys,numpy as np,jax.numpy as jnp,aquakin
from pathlib import Path
from scipy.optimize import minimize,brentq
warnings.simplefilter('ignore'); print(aquakin.__file__); d=Path(tempfile.mkdtemp())
(d/'m.yaml').write_text('''
model: {name: m}
species: [{name: A, units: g/m3, default_concentration: 10.0},{name: B, units: g/m3, default_concentration: 1.0},{name: C, units: g/m3, default_concentration: 0.0}]
parameters: {k1: {value: 0.4, units: 1/d, transform: positive_log, bounds: [0.01, 5.0], prior: {mean: 0.6, std: 0.03}}, k2: {value: 0.2, units: 1/d, transform: positive_log, bounds: [0.01, 5.0], prior: {mean: 0.25, std: 0.05}}}
reactions: [{name: r, rate: "k1*[A]", stoichiometry: {A: -1, B: 1}},{name: q, rate: "k2*[B]", stoichiometry: {B: -1, C: 1}}]
''')
m=aquakin.load_model_from_file(d/'m.yaml'); r=aquakin.BatchReactor(m,m.default_conditions(),settings=aquakin.SolverSettings(rtol=1e-7)); C0=jnp.array([10.,1.,0.]); t=np.linspace(.5,8,8); rng=np.random.default_rng(3)
def f(k1,k2,a,b): A=a*np.exp(-k1*t); return np.c_[A,b*np.exp(-k2*t)+a*k1*np.exp(-k1*t)*(t if abs(k2-k1)<1e-9 else -np.expm1(-(k2-k1)*t)/(k2-k1))]
SG=.4; Y=f(.5,.2,10.5,1.)+SG*rng.standard_normal((8,2))
def direct(q,grid,pr,pool,sig,free,delta,bounds={}):
    names=[n for n in free if n!=q]
    def obj(v):
        v={'k1':.4,'k2':.2,'A':10.,'B':1.,**v}; e=f(v['k1'],v['k2'],v['A'],v['B'])-Y
        o=np.sum(4*np.log(np.sum(e**2,0))) if sig=='estimate' else .5*np.sum(e**2)/SG**2
        for n,(mu,s) in pr.items():
            if n in free or n==q: o+=.5*((v[n]-mu)/s)**2
        if pool:
            for n in 'AB':
                if n in free or n==q: o+=.5*(np.log(v[n]/{'A':10.,'B':1.}[n])/pool)**2
        return o
    def p(x):
        if not names: return obj({q:x})
        best=np.inf
        for s0 in (1.,.9,1.1):
            x0=np.log([{'k1':.5,'k2':.21,'A':10.5,'B':1.}[n]*s0 for n in names]); bd=[tuple(np.log(bounds.get(n,(1e-2,5.) if n[0]=='k' else (1e-3,1e4)))) for n in names]
            z=minimize(lambda z:min(obj({q:x,**dict(zip(names,np.exp(z)))}),1e6),np.clip(x0,[b[0] for b in bd],[b[1] for b in bd]),bounds=bd,method='L-BFGS-B',options=dict(ftol=1e-15,gtol=1e-9)); best=min(best,z.fun)
        return best
    P=np.array([p(x) for x in grid]); i=P.argmin(); fine=np.linspace(grid[max(i-1,0)],grid[min(i+1,len(grid)-1)],41); lo=min(p(x) for x in fine)
    g=lambda x:p(x)-lo-delta; ci=[]
    for e in (grid[0],grid[-1]):
        ci.append(None if g(e)<0 else brentq(g,min(e,grid[i]),max(e,grid[i]),xtol=1e-9))
    return P-P.min(),ci
G={'k1':np.linspace(.3,.75,16),'k2':np.linspace(.08,.4,15),'A':np.linspace(7,14,15),'B':np.linspace(.3,3.,15)}
D={'k1':(.6,.03),'k2':(.25,.05)}
def case(tag,q,free,pr=None,prc=None,pool=None,sig=SG,bounds=None,**kw):
    pools=[n for n in free if n in 'AB']; rates=[n for n in free if n not in 'AB']
    fic=aquakin.FreeICConfig(pools,prior_log_std=pool,bounds=bounds or (1e-3,1e4)) if pools or pool else None
    P=aquakin.profile_likelihood(r,C0,Y,t,rates,grid=G[q],**({'profile_ic':q} if q in 'AB' else {'profile_param':q}),observed_species=['A','B'],sigma=sig,priors=prc,free_ic=fic,optimizer=aquakin.OptimizerConfig(n_starts=1),**kw)
    dl,ci=direct(q,G[q],pr or {},pool,sig,free,P.delta,{n:(bounds or (1e-3,1e4)) for n in pools})
    er=np.nanmax(np.abs(P.delta_loss-dl)[dl<20]); rel=[None if a is None or b is None else (a/b-1) for a,b in zip(P.ci,ci)]
    bad=er>.02 or any((a is None)!=(b is None) for a,b in zip(P.ci,ci)) or any(x is not None and abs(x)>.01 for x in rel)
    print(f'{tag:34} GOT ci',tuple(x and round(x,5) for x in P.ci),'RIGHT',tuple(x and round(x,5) for x in ci),f'max|d loss| {er:.1e} delta {P.delta:.6f}','<<<' if bad else '',flush=True)
    return P
if __name__=='__main__':
    PC=aquakin.PriorConfig
    for sig in ((SG,) if len(sys.argv)<2 else ('estimate',)):
        print('sigma',sig)
        P=case('no prior k1','k1',['k1','k2'],sig=sig); print('   digits',repr(P.loss[3]),repr(P.ci),repr(P.delta))
        P=case('no prior pool A','A',['k1','k2','A'],sig=sig); print('   digits',repr(P.loss[3]),repr(P.ci),repr(P.delta))
        case('declared priors, k1','k1',['k1','k2'],D,PC(),sig=sig)
        case('extra prior only on k1','k1',['k1','k2'],{'k1':(.55,.02)},PC(extra={'k1':(.55,.02)},use_model=False),sig=sig)
        case('prior only on k2, profile k1','k1',['k1','k2'],{'k2':(.25,.05)},PC(extra={'k2':(.25,.05)},use_model=False),sig=sig)
        case('k1 not in free_params','k1',['k2'],D,PC(),sig=sig)
        case('pool A log prior','A',['k1','k2','A'],pool=.02,sig=sig)
        case('pool A+B prior, rate priors','A',['k1','k2','A','B'],D,PC(),pool=.1,sig=sig)
        case('pool A bounded (9,10.4)','A',['k1','k2','A'],pool=.05,sig=sig,bounds=(9.,12.))
        case('k1, pools with prior','k1',['k1','k2','A','B'],D,PC(),pool=.1,sig=sig)
        case('delta given','k1',['k1','k2'],D,PC(),sig=sig,delta=1.0)
