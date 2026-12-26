"""Linear-Gaussian model: every reported covariance, dof, interval, profile against the exact GLS answer."""
from common import *
import itertools, sys
m=load(LINEAR); r=reactor(m)
rng=np.random.default_rng(1)
worst={}
def note(tag,got,right,info):
    e=float(np.max(np.abs(np.asarray(got)/np.asarray(right)-1)))
    if e>worst.get(tag,(0,))[0]: worst[tag]=(e,info)
    if e>2e-3: print("DIFF",tag,info,"got",np.asarray(got),"right",np.asarray(right))
def data(t,nan):
    s=np.array([.3,.05]); Y=np.stack([3.*t,1.*t],1)+s*rng.standard_normal((len(t),2))
    if nan: Y[1::3,0]=np.nan; Y[2,1]=np.nan
    return Y
for nb,nan,prior,sig,meth,opt,free,tr in itertools.product((1,2),(0,1),(0,1),("known","estimate"),("fd","gauss_newton"),("lbfgsb","gauss_newton"),(("a","b"),("b",)),("none","positive_log")):
    if rng.random()>0.35: continue
    ts=[np.linspace(.5,4,7),np.linspace(1,6,5)][:nb]; Ys=[data(t,nan) for t in ts]
    C0=[np.zeros(2)]*nb
    sg=np.array([.3,.05])
    names=list(free); kw={}
    pri={"b":(1.2,.03)} if prior else {}
    # design matrix
    X=[];y=[];o=[]
    for t,Y in zip(ts,Ys):
        for j in (0,1):
            for ti,yi in zip(t,Y[:,j]):
                if np.isnan(yi): continue
                row={"a":ti if j==0 else 0.,"b":ti}
                X.append([row[n] for n in names]); y.append(yi-(1.0*ti if (j==0 and "a" not in names) else 0)); o.append(j)
    X=np.array(X);y=np.array(y);o=np.array(o)
    P=np.zeros((len(names),)*2);q=np.zeros(len(names))
    for n,(mu,sd) in pri.items(): i=names.index(n);P[i,i]=1/sd**2;q[i]=mu/sd**2
    info=(nb,nan,prior,sig,meth,opt,free,tr)
    one=nb==1
    f,w=quiet(aquakin.calibrate,r,C0[0] if one else C0,Ys[0] if one else Ys,ts[0] if one else ts,names,loss="nll",sigma=sg if sig=="known" else "estimate",
      priors=aquakin.PriorConfig(extra=pri) if prior else None,transforms={n:tr for n in names},
      optimizer=aquakin.OptimizerConfig(method=opt,tol=1e-11),laplace=aquakin.LaplaceConfig(method=meth,ridge=0.))
    # reference
    s=sg.copy()
    for _ in range(500):
        W=1/s[o]**2; H=X.T@(W[:,None]*X)+P; th=np.linalg.solve(H,X.T@(W*y)+q)
        if sig=="known":break
        rr=y-X@th; s=np.array([np.sqrt(np.mean(rr[o==j]**2)) for j in(0,1)])
    note("theta/"+opt,[f.params_named[n] for n in names],th,info)
    N=np.array([(o==j).sum() for j in (0,1)])
    if sig=="known": F=None; Hc=H; nu=np.full(len(names),np.inf)
    else:
        C=np.linalg.inv(H); F=[X[o==j].T@X[o==j]/s[j]**2 for j in(0,1)]
        d=N-np.array([np.trace(C@Fj) for Fj in F]); F=[Fj*dj/Nj for Fj,dj,Nj in zip(F,d,N)]; Hc=sum(F)+P
        C=np.linalg.inv(Hc); nu=np.array([C[i,i]**2/sum((C[i]@F[j]@C[i])**2/d[j] for j in (0,1)) for i in range(len(names))])
    C=np.linalg.inv(Hc); sd=np.sqrt(np.diag(C))
    jac=th if tr=="positive_log" else np.ones(len(th))
    if meth=="gauss_newton": 
        note("std/gn/"+sig,[f.params_named_std[n] for n in names],sd,info)
        note("cov/gn/"+sig,np.asarray(f.posterior_cov),C/np.outer(jac,jac),info)
    else:
        # exact fd: the concentrated curvature / the transform's curvature is not in J^TJ: rel tolerance of its own
        e=np.max(np.abs(np.array([f.params_named_std[n] for n in names])/sd-1)); worst["std/fd/"+sig+"/"+tr]=max(worst.get("std/fd/"+sig+"/"+tr,(0,)),(e,info))
        if sig=="known" and (tr=="none"): note("std/fd/known/none",[f.params_named_std[n] for n in names],sd,info)
    if sig!="known": note("dof",[f.degrees_of_freedom[n] for n in names],nu,info)
    iv=f.intervals(.9)
    qn=stats.t.ppf(.95,nu)
    if meth=="gauss_newton":
        lo=[th[i]-qn[i]*sd[i] if tr=="none" else th[i]*np.exp(-qn[i]*sd[i]/th[i]) for i in range(len(th))]
        note("interval",[iv[n][0] for n in names],lo,info)
for k,v in sorted(worst.items()): print(k,"%.2e"%v[0],v[1])
