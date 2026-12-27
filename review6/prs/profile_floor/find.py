"""Find Monod fits (exact solution) where the profile of mu has a wall that the three rules treat differently."""
from core import *; from scipy.special import lambertw
ex=lambda mu,K,T,A0:K*np.real(lambertw(A0/K*np.exp((A0-mu*T)/K)))
def prof(T,y,kb,mus,s,A0,est):
    Ks=np.geomspace(kb[0],kb[1],250)[:,None]; L=[]
    for u in mus: q=((y-ex(u,Ks,T[None],A0))**2).sum(1); L.append(q.min())
    L=np.array(L); return len(T)/2*np.log(L) if est else L/2/s**2
T0=None
rng=np.random.default_rng(0); hits=[]
for t in range(300):
    A0=5.; K0=rng.uniform(2,12); T=np.sort(rng.uniform(.3,8,int(rng.integers(5,12)))); s=rng.uniform(.02,.2); est=bool(rng.random()<.5); sd=int(rng.integers(1e6)); y=ex(1.,K0,T,A0)+s*np.random.default_rng(sd).normal(size=len(T)); 
    kb=(K0*rng.uniform(.1,.95),K0*3) if rng.random()<.5 else (K0*.2,K0*rng.uniform(1.02,1.6))
    fine=np.linspace(.2,2.6,241); L=prof(T,y,kb,fine,s,A0,est); d=2.2; z=L-L.min(); ok=np.flatnonzero(z<d)
    if ok[0]==0 or ok[-1]==len(z)-1: continue
    a,b=fine[ok[0]],fine[ok[-1]]; W=b-a; n=int(rng.choice([9,11,13])); g=np.linspace(a-.15*W-.02,b+rng.uniform(.1,.5)*W,n); y2=np.interp(g,fine,z); dl=y2-y2.min(); low=(dl<d).sum(); 
    if low<3: continue
    c={k:v[0](g,dl,d) for k,v in T_.items()} if 0 else {k:v[0](g,dl,d) for k,v in core_T.items()} if 0 else None
    hits.append((A0,K0,T,s,est,sd,kb,(a,b),g,dl))
import core
out=[]
for h in hits:
    c={k:v[0](h[8],h[9],2.2) for k,v in core.T.items()}; a,b=h[7]
    e={k:max(abs((v[0] if v[0] is not None else 9)-a),abs((v[1] if v[1] is not None else 9)-b))/(b-a) for k,v in c.items()}; out.append((e['main']-e['branch'],e,c,h))
E_=np.array([[o[1][k] for k in('branch','main','old')] for o in out]); print(len(out),'fits; mean error/width b/m/o',np.minimum(E_,1).mean(0).round(4),'branch worse than main >1%',int((E_[:,0]>E_[:,1]+.01).sum()),'better >5%',int((E_[:,0]<E_[:,1]-.05).sum()),'worse than 0.6.0 >5%',int((E_[:,0]>E_[:,2]+.05).sum()))
out.sort(key=lambda o:-o[0])
import pickle; pickle.dump([o[3] for o in out[:4]],open('hits.pkl','wb'))
for o in out[:4]+sorted(out,key=lambda o:-(o[1]['branch']-o[1]['old']))[:2]: h=o[3]; print({k:round(float(v),3) for k,v in o[1].items()},'K0',round(h[1],2),'kb',np.round(h[6],2).tolist(),'est',h[4],'n',len(h[2]),'true',np.round(h[7],3).tolist(),{k:tuple(None if x is None else round(float(x),3) for x in v) for k,v in o[2].items()},'dl',h[9].round(2).tolist())
