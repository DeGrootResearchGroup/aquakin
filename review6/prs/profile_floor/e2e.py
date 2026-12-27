"""Monod uptake A' = -mu A/(K+A), A measured; profile of mu with K refitted within bounds: where K meets its bound the profile turns into a wall. RIGHT: exact solution by Lambert W, K minimized on a fine grid."""
import warnings; warnings.simplefilter('ignore'); import sys,time,numpy as np,jax.numpy as jnp,aquakin; from aquakin import *; from scipy.special import lambertw; from scipy.stats import t as st; from scipy.optimize import minimize_scalar,brentq
TREE=aquakin.__file__.split('/')[-3]; m=aquakin.load_model_from_file('monod.yaml'); r=aquakin.BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=1e-8,atol=1e-10))
T=np.array([.5,1.,2.,3.,3.6,4.2,4.8,5.4,6.,7.,8.]); ex=lambda mu,K,T=T,A0=5.:K*np.real(lambertw(A0/K*np.exp(np.minimum((A0-mu*T)/K,690.))))
rng=np.random.default_rng(3); 
def plantA(mu,K,T,A0=5.,V=1.,Q=0.): return None
def exact(y,s,kb,mus,n,est,f=ex):
    def sse(mu):
        L=lambda K:np.sum((y-f(mu,K))**2); Ks=np.linspace(*kb,61); i=int(np.argmin([L(k) for k in Ks])); q=minimize_scalar(L,bounds=(Ks[max(i-1,0)],Ks[min(i+1,60)]),method='bounded',options=dict(xatol=1e-10)); return min(q.fun,L(Ks[i]))
    v=np.array([sse(u) for u in mus]); return n/2*np.log(v) if est else v/2/s**2
def go(lab,s,kb,g,est,seed=3,warm=None):
    rng=np.random.default_rng(seed); y=ex(1.,1.)+s*rng.normal(size=len(T)); n=len(T); fine=np.linspace(.6,1.6,4001 if 0 else 1201); L=exact(y,s,kb,fine,n,est); L=L-L.min()
    a=time.time()
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter('always'); p=aquakin.profile_likelihood(r,m.default_concentrations(),y[:,None],T,['r.mu','r.K'] if 'r.mu' in m.parameters else [k for k in m.parameters if k.endswith(('mu','K'))],grid=g,profile_param=[k for k in m.parameters if k.endswith('mu')][0],observed_species=['A'],loss='nll',sigma='estimate' if est else s,priors=None,optimizer=OptimizerConfig(n_starts=1,bounds={[k for k in m.parameters if k.endswith('K')][0]:kb}))
    d=p.delta; ok=np.flatnonzero(L<d); R=[None if ok[0]==0 else fine[ok[0]],None if ok[-1]==len(fine)-1 else fine[ok[-1]]]; q=lambda c:tuple(None if x is None else round(float(x),4) for x in c)
    print(f"{TREE} {lab}: n grid {len(g)} delta {d:.4f} low {int((p.delta_loss<d).sum())} RIGHT {q(R)} ci {q(p.ci)} at_bound {[len(f.at_bound) if f is not None else None for f in p.fits]} dl {np.round(p.delta_loss,2).tolist()} {time.time()-a:.0f}s {sorted({str(w.message)[:110] for w in W if 'x64' not in str(w.message)})}",flush=True)
if __name__=='__main__':
    for est in(False,True):
        for kb,lab in(((.8,3.),'K at its low bound'),((.2,1.1),'K at its high bound'),((.05,5.),'K free')):
            for n,(a,b) in((9,(.8,1.3)),(15,(.75,1.35)),(7,(.85,1.2))): go(f'{"estimate" if est else "sigma .15"} {lab}',.15,kb,np.linspace(a,b,n),est)
