"""Thresholds and intervals of profiles whose right answer is a closed form. RIGHT delta = (N/2) log(1 + t^2/nu), nu = N - (quantities the data see)."""
import warnings,sys,time; warnings.simplefilter('ignore')
import numpy as np,jax,jax.numpy as jnp,aquakin; from aquakin import *; from scipy.stats import t as st
TREE=aquakin.__file__.split('/')[-3]; FX='/tmp/claude-0/s/258095737608/scratchpad/pr/prof/tests/fixtures/'
c=aquakin.load_model_from_file(FX+'decay_chain.yaml'); s2=aquakin.load_model_from_file(FX+'two_rate_decay.yaml')
R=lambda m,**k:aquakin.BatchReactor(m,m.default_conditions(),**k)
rc,rs=R(c),R(s2); E=dict(loss='nll',sigma='estimate',priors=None,optimizer=OptimizerConfig(n_starts=1))
T=np.array([2.,5.,9.,14.,20.,3.,7.,11.]); W=np.array([.02,-.03,.02,.01,-.02,-.01,.015,-.02])
rise=lambda n,nu: n/2*np.log1p(st.ppf(.975,nu)**2/nu) if nu>0 else np.inf
def run(lab,r,obs,t,free,right=None,g=None,**kw):
    if sys.argv[1:] and not any(a in lab for a in sys.argv[1:]): return
    o=np.argsort(t); t=np.asarray(t)[o]; obs=np.asarray(obs)[o]
    with warnings.catch_warnings(record=True) as Wn:
        warnings.simplefilter('always'); a=time.time()
        try: p=aquakin.profile_likelihood(r,kw.pop('C0',r.model.default_concentrations()),obs,t,free,**{**E,'grid':np.linspace(.05,.2,31) if g is None else g,**({} if 'profile_ic' in kw else {'profile_param':free[0]}),**kw}); f=lambda x:'open' if x is None else f'{x:.5f}'; out=f"delta {p.delta:.5f} ci ({f(p.ci[0])}, {f(p.ci[1])})"
        except Exception as e: out=type(e).__name__+' '+str(e)[:200]; p=None
    bad='' if right is None or p is None or abs(p.delta-right)<=2e-3*right or (np.isinf(right) and np.isinf(p.delta)) else '   <<<<'
    print(f"{TREE:9}{lab:42} RIGHT {'' if right is None else f'{right:.5f}'} GOT {out}{bad} {time.time()-a:.0f}s {sorted({str(w.message)[:110] for w in Wn if 'x64' not in str(w.message)})}",flush=True); return p
A=lambda t,k=.1:np.exp(-k*t)
def B(t,k1=.1,k2=.05): return k1/(k2-k1)*(np.exp(-k1*t)-np.exp(-k2*t))
if __name__=='__main__':
    y=lambda n:(A(T[:n])+W[:n])[:,None]
    for n in(5,3,2): run(f'one output n={n}, k2 unseen',rc,y(n),T[:n],['k1','k2'],rise(n,n-1),observed_species=['A'])
    run('one output n=5, k2 k3 unseen, no transform',rc,y(5),T[:5],['k1','k2','k3'],rise(5,4),observed_species=['A'],transforms=dict.fromkeys(['k1','k2','k3'],'none'))
    run('one output n=5, log transforms',rc,y(5),T[:5],['k1','k2'],rise(5,4),observed_species=['A'],transforms=dict.fromkeys(['k1','k2'],'positive_log'))
    b=(B(T)+W)[:,None]; run('B observed, n=8, all seen but k3',rc,b,T,['k1','k2','k3'],rise(8,6),observed_species=['B'])
    run('B observed, n=8, both seen',rc,b,T,['k1','k2'],rise(8,6),observed_species=['B'])
    run('pool A0 fitted, k2 unseen, n=5',rc,y(5),T[:5],['k1','k2'],rise(5,3),observed_species=['A'],free_ic=FreeICConfig(['A']))
    run('profile of pool A, k1 seen k2 not',rc,y(5),T[:5],['k1','k2'],rise(5,3),observed_species=['A'],profile_ic='A',g=np.linspace(.8,1.2,31))
    run('pool C (unseen) fitted beside, n=5',rc,y(5),T[:5],['k1','k2'],rise(5,4),observed_species=['A'],free_ic=FreeICConfig(['B']))

    q=(np.exp(-T[:5]/8)+W[:5])[:,None]
    for tr in('none','positive_log'): run(f'sum k1+k2, one output, {tr}',rs,q,T[:5]/8,['A_to_B.k1','A_to_B.k2'],rise(5,4),observed_species=['A'],g=np.linspace(.2,.9,29),transforms=dict.fromkeys(['A_to_B.k1','A_to_B.k2'],tr),optimizer=OptimizerConfig(n_starts=1,bounds={'A_to_B.k2':(.4,.6)}))
    m=lambda C,pr:jnp.stack([C[1]+C[2]+C[3]]); run('cancelled: B+C+D observed, k2 k3 unseen',rc,1-y(5),T[:5],['k1','k2','k3'],rise(5,4),observation_fn=m)
    run('cancelled, n=3',rc,1-y(3),T[:3],['k1','k2','k3'],rise(3,2),observation_fn=m)
