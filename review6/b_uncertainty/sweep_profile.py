"""Profile likelihood intervals against a scipy profile of the closed-form objective; thresholds against theory."""
from common import *
m=load(CHAIN); r=reactor(m,1e-9,1e-12)
t=np.array([.5,1,2,3,5,8.]); rng=np.random.default_rng(3); sg=np.array([.08,.06])
Y=chain(.5,.2,.6,1.,0.,t)+sg*rng.standard_normal((6,2)); C0=np.array([1.,0.])
Y1=Y.copy(); Y1[2,0]=np.nan
def ref(names,prof,sig,obs,delta,grid,pri,ic,Y):
    cols=[0,1] if obs is None else obs
    def obj(th,v):
        p=dict(k1=.5,k2=.2,f=.6,A0=1.); p.update({n:np.exp(x) for n,x in zip(names,th)}); p[prof]=v
        M=chain(p["k1"],p["k2"],p["f"],p["A0"],0.,t); L=0
        for j in cols:
            ok=~np.isnan(Y[:,j]); e=M[ok,j]-Y[ok,j]
            L+= np.sum(e**2)/2/sg[j]**2 if sig=="known" else ok.sum()/2*np.log(np.sum(e**2))
        for q,(mu,sd) in pri.items(): L+=.5*((p[q]-mu)/sd)**2
        if ic and "A0" in names: L+=.5*(np.log(p["A0"])/ic)**2
        return L
    def pl(v):
        return min(optimize.minimize(obj,x0,args=(v,),method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-11,maxiter=4000)).fun for x0 in [np.log([dict(k1=.5,k2=.2,f=.6,A0=1.)[n] for n in names])])
    o=optimize.minimize_scalar(pl,bounds=(grid[0],grid[-1]),method="bounded",options=dict(xatol=1e-7))
    out=[]
    for e in (grid[0],grid[-1]):
        g=lambda v:pl(v)-o.fun-delta
        out.append(optimize.brentq(g,*sorted((e,o.x)),xtol=1e-7) if g(e)>0 else None)
    return tuple(out)
P=aquakin.PriorConfig
for label,free,prof,obs,sig,pri,ic,grid,YY in [
 ("known 2 out",["k1","k2"],"k2",None,"known",{},None,np.linspace(.08,.4,17),Y),
 ("est 1 out",["k2","f"],"k2",[1],"estimate",{},None,np.linspace(.03,.6,20),Y),
 ("est 2 out nan",["k1","k2"],"k1",None,"estimate",{},None,np.linspace(.3,.9,20),Y1),
 ("prior nuisance",["k1","k2","f"],"k2",None,"known",{"f":(.55,.03)},None,np.linspace(.05,.4,20),Y1),
 ("prior nuisance est",["k1","k2","f"],"k2",None,"estimate",{"f":(.55,.03)},None,np.linspace(.05,.4,20),Y1),
 ("pool nuisance+prior",["k1"],"k1",None,"known",{},.05,np.linspace(.3,.8,17),Y),
 ("open side",["k2","f"],"f",[1],"known",{},None,np.linspace(.3,3.,17),Y),
]:
    kw=dict(free_ic=aquakin.FreeICConfig(["A"],prior_log_std=ic)) if ic else {}
    pr,w=quiet(aquakin.profile_likelihood,r,C0,YY if obs is None else YY[:,obs],t,free,grid=grid,profile_param=prof,sigma=(sg if obs is None else sg[obs]) if sig=="known" else "estimate",
      observed_species=None if obs is None else [["A","B"][j] for j in obs],priors=P(extra=pri) if pri else None,transforms={n:"positive_log" for n in free},optimizer=OPT,**kw)
    names=[n for n in free if n!=prof]+(["A0"] if ic else [])
    print(label,"delta",round(pr.delta,4),"got",pr.ci,"right",ref(names,prof,sig,obs,pr.delta,grid,pri,ic,YY),w[:1])
