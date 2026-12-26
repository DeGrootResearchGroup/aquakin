"""Random feature combinations on A->B->C against a numpy reference: Laplace (GN and FD), dof, intervals, pool/fraction std,
the sampler's density, save/load, identifiability() std."""
from common import *
import sys
from aquakin.integrate.calibration.sampling import _log_density
m=load(CHAIN); r=reactor(m,1e-10,1e-13)
seed0,n=int(sys.argv[1]),int(sys.argv[2])
fw=dict(none=lambda u:u,positive_log=np.exp,logit=lambda u:1/(1+np.exp(-u)))
def jacf(F,x,h=1e-5): return np.stack([(F(x+h*s*e)-F(x-h*s*e))/(2*h*s) for e,s in zip(np.eye(len(x)),np.maximum(abs(x),.1))],-1)
for seed in range(seed0,seed0+n):
    g=np.random.default_rng(seed); ch=lambda *a:a[g.integers(len(a))]
    free=list(ch(("k1","k2"),("k1",),("k2","f"),("k1","k2","f"),())); trs=[ch("none","positive_log")if x!="f" else ch("none","logit") for x in free]
    ic=ch(None,"A","AB","split") if free else ch("A","AB"); nd=ch(1,1,2); obs=ch([0,1],[0,1],[0]) ; 
    if obs==[0]: free=[x for x in free if x=="k1"]; trs=trs[:len(free)]; ic=None if free else "A"; 
    if obs==[0] and ic=="A" and ch(0,1): pass
    sig=ch("known","estimate","estimate","timevar"); meth=ch("fd","gauss_newton"); inc=ch(True,True,False); ridge=ch(1e-6,0.,1e-2); tu=ch(None,"h"); ics=ch(None,.1)
    pri={x:(dict(k1=.55,k2=.22,f=.55)[x],dict(k1=.05,k2=.05,f=.1)[x]) for x in free if ch(0,0,1)}
    ts=[np.sort(g.uniform(.2,9,g.integers(5,9))) for _ in range(nd)]; C0=[np.array([1.,.3]),np.array([.6,.2])][:nd]
    sg=np.array([.02,.03]); Ys=[]; SG=[]
    for t,c in zip(ts,C0):
        Y=chain(.5,.2,.6,*c,t); s=np.broadcast_to(sg,Y.shape)*(1+(np.arange(len(t))[:,None]%3 if sig=="timevar" else 0)); Y=Y+s*g.standard_normal(Y.shape)
        if ch(0,1): Y[1,0]=np.nan
        if ch(0,1) and len(obs)>1: Y[2,1]=np.nan
        Ys.append(Y[:,obs]); SG.append(s[:,obs])
    sp={"A":["A"],"AB":["A","B"],"split":["A","B"],None:[]}[ic]; pidx=[["A","B"].index(x) for x in sp]
    fac=24. if tu=="h" else 1.
    sarg="estimate" if sig=="estimate" else (SG if nd>1 else SG[0])
    kw=dict(free_ic=aquakin.FreeICConfig(sp,prior_log_std=ics,fixed_total=ic=="split")) if ic else {}
    one=nd==1
    f,w=quiet(aquakin.calibrate,r,C0[0] if one else C0,Ys[0] if one else Ys,ts[0]*fac if one else [t*fac for t in ts],free,observed_species=[["A","B"][j] for j in obs],loss="nll",sigma=sarg,time_unit=tu,
       priors=aquakin.PriorConfig(extra=pri) if pri else None,transforms=dict(zip(free,trs)),optimizer=aquakin.OptimizerConfig(method="gauss_newton",tol=1e-12,use_model_bounds=False),laplace=aquakin.LaplaceConfig(method=meth,ridge=ridge,include_ic=inc),**kw)
    cfg=(seed,free,trs,ic,nd,obs,sig,meth,inc,ridge,tu,ics,list(pri),[len(t) for t in ts])
    d=len(free); mt={None:0,"A":1,"AB":2,"split":1}[ic]; bad=[]
    def unpack(th):
        p=dict(k1=.5,k2=.2,f=.6); p.update({n_:fw[tr](u) for n_,tr,u in zip(free,trs,th)}); c=[]
        for k in range(nd):
            x=C0[k].copy(); z=th[d+k*mt:d+(k+1)*mt]
            if ic=="split": T=x.sum(); x=T*np.array([1,np.exp(z[0])])/(1+np.exp(z[0]))
            elif ic: x[pidx]=np.exp(z)
            c.append(x)
        return p,c
    def resid(th):
        p,c=unpack(th); R=[(chain(p["k1"],p["k2"],p["f"],*c[k],ts[k])[:,obs]-Ys[k]) for k in range(nd)]
        return [np.concatenate([np.nan_to_num(R[k][:,j]/(SG[k][:,j] if sig!="estimate" else 1.)) for k in range(nd)]) for j in range(len(obs))]
    c0=np.concatenate([[np.log(C0[k][1]/C0[k][0])] if ic=="split" else np.log(C0[k][pidx]) for k in range(nd)]) if ic else np.zeros(0)
    def prir(th):
        p,_=unpack(th); out=[(p[x]-mu)/sd for x,(mu,sd) in pri.items()]
        if ic and ics: out+=list((th[d:]-c0)/ics)
        return np.array(out) if out else np.zeros(1)
    N=np.array([sum(np.sum(~np.isnan(Y[:,j])) for Y in Ys) for j in range(len(obs))],float)
    def neg(th):
        R=resid(th); a=.5*np.sum(prir(th)**2)
        return a+(sum(.5*np.sum(x**2) for x in R) if sig!="estimate" else sum(.5*nj*np.log(np.sum(x**2)) for nj,x in zip(N,R)))
    rec=f._fit_record; th=rec.theta_map
    if f.at_bound: print("bound",cfg,f.at_bound); continue
    # sampler density
    for space in("transformed","physical"):
        lp=jax.jit(_log_density(rec.problem,rec.forward_model,space)); q=[th+.1*g.standard_normal(len(th)) for _ in range(2)]
        def J(x): return 0 if space=="transformed" else sum(np.log({"none":1,"positive_log":fw[tr](u),"logit":fw[tr](u)*(1-fw[tr](u))}[tr]) for tr,u in zip(trs,x))
        got=float(lp(q[0])-lp(q[1])); right=-neg(q[0])+J(q[0])+neg(q[1])-J(q[1])
        if abs(got-right)>1e-5*max(1,abs(right)): bad.append(("density",space,got,right))
    gr=jacf(lambda x:np.array([neg(x)]),th)[0]
    joint=bool(ic) and (inc or not d); nr=len(th) if joint else d
    Js=[jacf(lambda x,j=j:resid(x)[j],th) for j in range(len(obs))]; JP=jacf(prir,th); P=JP.T@JP
    if sig!="estimate": Fg=sum(J.T@J for J in Js)+P; nu=np.full(nr,np.inf); H=Fg[:nr,:nr]; scale=None
    else:
        F=[J.T@J*nj/np.sum(x**2) for J,x,nj in zip(Js,resid(th),N)]   # J'J / (SSE/N)
        C=np.linalg.pinv(sum(F)+P,rcond=1e-14); dof=N-[np.trace(C@Fj) for Fj in F]
        F2=[(Fj*dj/nj)[:nr,:nr] for Fj,dj,nj in zip(F,dof,N)]; H=sum(F2)+P[:nr,:nr]; Cc=np.linalg.inv(H)
        nu=np.array([Cc[i,i]**2/sum((Cc[i]@Fj@Cc[i])**2/dj for Fj,dj in zip(F2,dof)) for i in range(nr)])
        scale=np.sqrt(np.diag(np.linalg.inv((sum(F)+P)[:nr,:nr]))/np.diag(Cc))
    if meth=="fd":
        Hn=np.array([[0.]*nr]*nr); h=1e-4
        for a in range(nr):
            for b in range(nr):
                ea,eb=np.eye(len(th))[a]*h*max(abs(th[a]),.3),np.eye(len(th))[b]*h*max(abs(th[b]),.3)
                Hn[a,b]=(neg(th+ea+eb)-neg(th+ea-eb)-neg(th-ea+eb)+neg(th-ea-eb))/(4*ea[a]*eb[b])
        H=Hn if scale is None else Hn*np.outer(scale,scale)
    if np.linalg.eigvalsh(H*np.outer(1/np.sqrt(abs(np.diag(H))),1/np.sqrt(abs(np.diag(H)))))[0]<1e-6: print("ill",cfg,w); continue
    C=np.linalg.inv(H+ridge*np.diag(np.diag(H))); sd=np.sqrt(np.diag(C)); names=(f.joint_names if joint else f.parameter_names)
    def cmp(tag,got,right,tol):
        e=np.max(np.abs(np.asarray(got,float)/np.asarray(right,float)-1)) if len(right) else 0
        if not e<tol: bad.append((tag,np.asarray(got),np.asarray(right)))
    tol=1e-3 if meth=="gauss_newton" else 1e-2
    cmp("cov",np.sqrt(np.diag(np.asarray(f.joint_cov if joint else f.posterior_cov))),sd,tol)
    dp=np.array([{"none":1,"positive_log":fw[tr](u),"logit":fw[tr](u)*(1-fw[tr](u))}[tr] for tr,u in zip(trs,th)])
    if d: cmp("std",[f.params_named_std[x] for x in free],sd[:d]*dp,tol)
    if sig=="estimate": cmp("dof",[f.degrees_of_freedom[x] for x in names],nu,1e-3 if one or 1 else 1)
    iv=f.intervals(.8); qn=stats.t.ppf(.9,nu); tt=trs+["positive_log"]*(len(names)-d)
    cmp("interval",[iv[x][1] for x in names],[fw[t_](u+qq*s_) for t_,u,qq,s_ in zip(tt,th,qn,sd)],tol)
    if joint:
        for k in range(nd):
            sl=slice(d+k*mt,d+(k+1)*mt); pools=unpack(th)[1][k][pidx]
            if ic=="split": phi=pools[1]/pools.sum(); right=np.full(2,phi*(1-phi)*sd[d+k]); cmp("fr",list(f.ic_fractions_std[k].values()),right,tol); right=right*pools.sum()
            else: right=pools*sd[sl]
            cmp("pool std",list(f.ic_named_std[k].values()),right,tol)
    if meth=="gauss_newton":
        rep=aquakin.identifiability(f); std=rep.std; cmp("ident",[std[x] for x in names],[s_ for s_ in sd] ,np.inf)
        ident=np.array([std[x] for x in names]); a=ident/sd; 
        if ridge<1e-3 and not (np.allclose(a,1,atol=1e-2) or np.allclose(a[:d],dp,rtol=1e-2)): bad.append(("identstd",ident,sd,dp))
    p=tempfile.mkdtemp()+"/s"; f.save(p); L=aquakin.load_calibration(p)
    if L.intervals()!=f.intervals() or L.ic_named_std!=f.ic_named_std or (d and not np.array_equal(L.posterior_draws(m,5),f.posterior_draws(m,5))): bad.append(("load",))
    print("ok " if not bad else "BAD",cfg,*bad, "" if abs(gr).max()<1e-2 else "grad %.1e"%abs(gr).max(),flush=True)
