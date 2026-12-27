"""Coverage of the profile interval with the branch's own noise.several_outputs / profiled_dof / profile_rise_95, linear models, 4000 data sets each (binomial error 0.35 %). RIGHT 95 %.
The truth is inside when the profile's rise there is below the threshold. 'counting' gives every fitted quantity a degree of freedom (N - p), as base does for one output."""
import warnings; warnings.simplefilter('ignore')
import numpy as np; from aquakin.integrate.calibration import noise as Z
rng=np.random.default_rng(1)
def fit(X,rows,y,n,fix=None,prior=None):
    # concentrated NLL sum n_j/2 log(SSE_j) + prior, by iterated weighted least squares; fix=(i,value)
    p=X.shape[1]; k=[i for i in range(p) if fix is None or i!=fix[0]]; yy=y-(X[:,fix[0]]*fix[1] if fix else 0); A=X[:,k]; s=np.ones(len(n))*np.std(y)+1e-9; P=np.zeros((p,p)) if prior is None else np.diag(prior)
    for _ in range(200):
        w=1/s[rows]**2; b=np.linalg.lstsq(np.vstack([A*np.sqrt(w)[:,None],np.sqrt(P[np.ix_(k,k)])]),np.r_[yy*np.sqrt(w),np.zeros(len(k))],rcond=1e-12)[0]; r=yy-A@b; s2=np.array([np.sqrt(np.mean(r[rows==j]**2)) for j in range(len(n))]); s2=np.maximum(s2,1e-14)
        if np.max(abs(s2/s-1))<1e-11: break
        s=s2
    full=np.zeros(p); full[k]=b; 
    if fix: full[fix[0]]=fix[1]
    return float(np.sum(n*np.log(s2))+.5*full@P@full),s2
def cover(lab,X,rows,sig,i=0,M=4000,prior=None,th=None):
    rows=np.asarray(rows); n=np.bincount(rows).astype(float); p=X.shape[1]; hit=cnt=inf=0; D=[]
    pr=np.zeros((0,p)) if prior is None else np.sqrt(np.diag(prior)); J=np.vstack([X,pr]); R=np.r_[rows,-np.ones(len(pr),int)]
    for _ in range(M):
        tr=np.zeros(p); 
        if prior is not None: tr=np.where(np.asarray(prior)>0,rng.normal(size=p)/np.sqrt(np.maximum(prior,1e-300)),0.)
        y=X@tr+rng.normal(size=len(rows))*np.asarray(sig)[rows]; L,s=fit(X,rows,y,n,prior=prior); L0,_=fit(X,rows,y,n,(i,tr[i]),prior=prior)
        _,rms=Z.several_outputs(n,J,R,s,np.zeros(p,bool),p); d,q=Z.profiled_dof(rms,i); de=Z.profile_rise_95(d,q) if d>0 and np.isfinite(q) else np.inf; nu=n.sum()-p; c=Z.profile_rise_95(nu,n.sum()/nu) if nu>0 else np.inf
        hit+=L0-L<=de; cnt+=L0-L<=c; inf+=np.isinf(de); D.append(d)
    print(f'{lab:52} covers {100*hit/M:.1f} %  | counting {100*cnt/M:.1f} % | median dof {np.median(D):.2f} | open {100*inf/M:.0f} %',flush=True)
x=lambda n:np.linspace(1,2,n)
def one(n,extra): return np.column_stack([x(n),*[np.zeros(n)]*extra])
for n,e in((5,1),(3,2),(2,1),(2,3)): cover(f'one output, n={n}, {e} unseen',one(n,e),[0]*n,[1.])
cover('one output n=3, slope and intercept (dof 1)',np.column_stack([x(3),np.ones(3)]),[0]*3,[1.]); cover('same, 1 unseen',np.column_stack([x(3),np.ones(3),np.zeros(3)]),[0]*3,[1.])
def two(n1,n2,unseen=0): X=np.zeros((n1+n2,3+unseen)); X[:n1,0]=x(n1); X[:n1,1]=1; X[n1:,0]=.5*x(n2)[::-1]; X[n1:,2]=1; return X,[0]*n1+[1]*n2
for n1,n2,s in((5,5,(1,1)),(5,5,(1,10)),(10,4,(1,.1)),(3,3,(1,1)),(3,8,(1,1))):
    for u in(0,1): X,r=two(n1,n2,u); cover(f'two outputs n={n1},{n2} noise {s} unseen {u}',X,r,s)
X,r=two(5,5,1); X[:5,0]=0; cover('profiled seen by output 2 only, noise (1,10), unseen 1',X,r,(1,10)); 
X=np.column_stack([x(5),x(5)**2,np.zeros(5)]); cover('prior on parameter 2, n=5, 1 unseen',X,[0]*5,[1.],prior=[0,4.,0]); cover('prior on the profiled one, n=5, 1 unseen',X,[0]*5,[1.],prior=[4.,0,0]); cover('prior on the unseen one, n=5',X,[0]*5,[1.],prior=[0,0,1.])
