"""design_criterion(subset) against exact algebra (mpmath, 60 digits): Schur complement with the tiny-prior limit of the nuisances."""
import sys,warnings,numpy as np,aquakin
from fractions import Fraction as Q
from decimal import Decimal as D,getcontext
from aquakin import design_criterion
warnings.simplefilter('ignore'); print(aquakin.__file__); getcontext().prec=60
def exact(Ji,scale,sub):
    """What is left of the subset's columns after projecting out the span of the nuisances' (exact rationals): J integer, scale per column."""
    cols=[[Q(int(x)) for x in Ji[:,j]] for j in range(Ji.shape[1])]; dot=lambda u,v:sum(x*y for x,y in zip(u,v)); B=[]
    for j in range(len(cols)):
        if j in sub: continue
        v=cols[j]
        for u in B: c=dot(v,u)/dot(u,u); v=[x-c*y for x,y in zip(v,u)]
        if any(v): B.append(v)
    R=[]
    for j in sub:
        v=cols[j]
        for u in B: c=dot(v,u)/dot(u,u); v=[x-c*y for x,y in zip(v,u)]
        R.append([x*Q(scale[j]) for x in v])
    return [[dot(u,v) for v in R] for u in R]
def crit(S,c):
    d=lambda q:D(q.numerator)/D(q.denominator)
    if len(S)==1: tr=det=lo=hi=d(S[0][0]); sing=S[0][0]==0; inv=None if sing else 1/tr
    else:
        dq=S[0][0]*S[1][1]-S[0][1]*S[1][0]; sing=dq==0; tr,det=d(S[0][0]+S[1][1]),d(dq)
        hi=(tr+(tr*tr-4*det).sqrt())/2; lo=det/hi if not sing else D(0); inv=None if sing else tr/det
    if c=='D': return -np.inf if sing else float(det.ln())
    if c=='A': return np.inf if sing else float(inv)
    if c=='E': return 0. if sing else float(lo)
    return np.inf if sing else float(hi/lo)
N='abcd'; r=np.random.default_rng(0)
def J0(kind):
    J=r.integers(-4,5,(7,4)).astype(float)
    if kind=='full': return J
    if kind=='c unseen': J[:,2]=0
    if kind=='c+d only': J[:,3]=J[:,2]
    if kind=='c,d unseen': J[:,2:]=0
    if kind=='a only as a+c': J[:,2]=J[:,0]
    if kind=='a unseen': J[:,0]=0
    if kind=='a unseen, d unseen': J[:,[0,3]]=0
    if kind=='a = c+d comb': J[:,0]=J[:,2]+J[:,3]
    if kind=='a+c only, d unseen': J[:,2]=J[:,0]; J[:,3]=0
    if kind=='c nearly unseen': J[:,2]=0; J[3,2]=1
    return J
kinds=['full','c unseen','c+d only','c,d unseen','c nearly unseen','a unseen','a unseen, d unseen','a only as a+c','a+c only, d unseen','a = c+d comb']
tot={}
for scale in ([1,1,1,1],[1,1,1e-9,1e3],[1e-9,1e3,1,1],[1e6,1,1e-6,1]):
  for k in kinds:
    for rep in range(6):
        Ji=J0(k); J=Ji*np.array(scale); F=J.T@J
        for sub in (['a'],['a','b'],['b']):
            S=exact(Ji,scale,[N.index(x) for x in sub])
            for c in ('D','A','E','modified_E'):
                w=crit(S,c)
                try: g=design_criterion(F,c,subset=sub,names=list(N))
                except Exception as e: g=type(e).__name__
                ok=isinstance(g,float) and (g==w or (np.isfinite(w) and np.isfinite(g) and abs(g-w)<=1e-7*max(abs(w),1e-300)) or (c=='D' and np.isfinite(w) and abs(g-w)<1e-6))
                key=(k,','.join(sub),str(scale)); t=tot.setdefault(key,[0,0,[]]); t[0]+=1; t[1]+=ok
                if not ok: t[2].append((c,g,w))
bad=[(k,t) for k,t in tot.items() if t[1]<t[0]]; print('cases',len(tot),'scores',sum(t[0] for t in tot.values()),'wrong in',len(bad))
for k,t in bad: print(k,f'{t[1]}/{t[0]} right; e.g.',[(c,None if isinstance(g,str) else float(f'{g:.4g}'),float(f'{w:.4g}')) for c,g,w in t[2][:4]])
