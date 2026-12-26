"""Plant Fisher information, fits, intervals, profiles and sensor ranking on two tanks with A->B->D (k1, k2), on either version.
RIGHT: the ODEs written by hand (scipy, rtol 1e-11), J by central differences in log k (or log of an initial pool), (J^T W J)^-1,
least squares by scipy, RSS/(N-p), Student t, and the profile re-optimised by hand."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *; from scipy.integrate import solve_ivp; from scipy.optimize import least_squares, minimize_scalar, brentq, minimize; from scipy.stats import t as T
from aquakin import LaplaceConfig, FreeICConfig, SweepConfig
print(aquakin.__file__); m=aquakin.load_model_from_file(os.path.join(os.path.dirname(os.path.abspath(__file__)),'chain3.yaml')); new=hasattr(aquakin.CalibrationResult,'intervals')
p=aquakin.Plant('p',time_unit='d'); C={'T':293.15}
p.add_unit(aquakin.CSTRUnit('t1',m,50.,['f'],conditions=C)); p.add_unit(aquakin.CSTRUnit('t2',m,80.,['f'],conditions=C)); p.add_influent('feed',InfluentExpression(m,Q='100+40*sin(2*pi*t)',composition={'A':'40+10*cos(2*pi*t)'}),to='t1'); p.connect('t1','t2'); p.register_stream('effluent','t2.out')
Y0=np.array([20.,5.,0.,10.,8.,2.]); y0=p.initial_state(overrides={'t1':jnp.asarray(Y0[:3]),'t2':jnp.asarray(Y0[3:])}); te=np.array([.1,.25,.4,.6,.9,1.3,2.]); I=aquakin.IntegratorConfig(rtol=1e-9,atol=1e-9) 
def sim(k,a0=20.,t=te):
    k1,k2=k
    def f(s,y):
        Q=100+40*np.sin(2*np.pi*s); a=y[:3]; b=y[3:]; ci=np.array([40+10*np.cos(2*np.pi*s),0,0]); r=lambda c:np.array([-k1*c[0],k1*c[0]-k2*c[1],k2*c[1]])
        return np.r_[Q/50*(ci-a)+r(a),Q/80*(a-b)+r(b)]
    y=Y0.copy(); y[0]=a0; return solve_ivp(f,(0,t[-1]),y,t_eval=t,rtol=1e-11,atol=1e-11,method='DOP853').y.T
OB=[PlantObservable('effluent',['A','B']),PlantObservable('t1',['B'])]; col=[3,4,1]
def jac(th,cols,n=2,h=1e-4):
    g=lambda x:sim(np.exp(x[:2]),np.exp(x[2]) if n==3 else 20.)[:,cols]
    return np.stack([(g(th+h*e)-g(th-h*e))/(2*h) for e in np.eye(n)],-1)   # (nt,nc,p)
def rel(a,b): return float(np.max(np.abs(np.asarray(a)-np.asarray(b))/np.max(np.abs(b))))
th=np.log([2.,1.]); P=['chain3.r1.k1','chain3.r2.k2']; tj=jnp.asarray(te)
s=np.array([.5,.3,.8]); J=jac(th,col); F=np.einsum('tca,c,tcb->ab',J,1/s**2,J)
fi=plant_fisher_information(p,OB,tj,P,sigma=list(s),y0=y0,t_span=(0.,2.)); cov=np.linalg.inv(F)
print('FIM given sigma: rel err',rel(fi.matrix,F),'std',fi.std(),'RIGHT',np.sqrt(np.diag(cov))*np.exp(th))
fr=plant_fisher_information(p,OB,tj,P,sigma=.05,relative_sigma=True,sigma_floor=.2,y0=y0,t_span=(0.,2.)); pr=sim([2.,1.])[:,col]; sr=np.maximum(.05*pr,.2); print('FIM relative+floor rel err (max)',rel(fr.matrix,np.einsum('tca,tc,tcb->ab',J,1/sr**2,J)),'(quadrature floor)',rel(fr.matrix,np.einsum('tca,tc,tcb->ab',J,1/((.05*pr)**2+.04),J)))
M=np.ones((7,3)); M[::2,1]=0; fm=plant_fisher_information(p,OB,tj,P,sigma=list(s),mask=jnp.asarray(M),y0=y0,t_span=(0.,2.)); print('FIM mask',rel(fm.matrix,np.einsum('tca,tc,tcb->ab',J,M/s**2,J)))
J3=jac(np.r_[th,np.log(20.)],col,3); F3=np.einsum('tca,c,tcb->ab',J3,1/s**2,J3); fc=plant_fisher_information(p,OB,tj,P,sigma=list(s),y0=y0,t_span=(0.,2.),free_ic=FreeICConfig(species=['t1.A'])); print('FIM free pool',rel(fc.matrix,F3),fc.names)
fv=plant_fisher_information(p,OB,tj,P,sigma=list(s),y0=y0,t_span=(0.,2.),mode='reverse'); print('FIM reverse',rel(fv.matrix,F))
sets=[SensorSet([('effluent',['A'])],sigma=.5),SensorSet([('effluent',['B'])],sigma=.3),SensorSet([('t1',['B'])],sigma=.8),SensorSet([('effluent',['A','B'])],sigma=[.5,.3])]
Fj=[np.einsum('ta,tb->ab',J[:,j],J[:,j])/s[j]**2 for j in range(3)]; Fs=[Fj[0],Fj[1],Fj[2],Fj[0]+Fj[1]]
for cr,fn in (('D',lambda F:np.linalg.slogdet(F)[1]),('A',lambda F:np.trace(np.linalg.inv(F))),('E',lambda F:np.linalg.eigvalsh(F)[0])):
    r=plant_rank_sensor_sets(p,sets,tj,P,criterion=cr,y0=y0,t_span=(0.,2.)); b=plant_rank_sensor_sets(p,sets[:2],tj,P,base=sets[2],criterion=cr,y0=y0,t_span=(0.,2.)); print('rank',cr,[(x.index,round(x.value,6)) for x in r],'RIGHT',[round(float(fn(f)),6) for f in Fs],'| base',[(x.index,round(x.value,6),round(x.improvement,6)) for x in b],'RIGHT',[(round(float(fn(Fj[2]+Fj[k])),6),round(float(fn(Fj[2]+Fj[k])-fn(Fj[2])),6)) for k in(0,1)])
rng=np.random.default_rng(3); Yo=pr+rng.normal(size=pr.shape)*s
def nll(th,c,sg,D): r=(sim(np.exp(th))[:,c]-D)/sg; return r.ravel()
def out(tag,c,sd,est=None,ci=None):
    print(tag,'fit',[c.params_named[k] for k in P],'std',[c.params_named_std[k] for k in P],'RIGHT std',list(sd)); 
    if ci is not None and new: print('    interval',[tuple(round(x,5) for x in v) for v in c.intervals().values()],'RIGHT',[tuple(np.round(x,5)) for x in ci],'dof',c.degrees_of_freedom)
for tag,cols,obs in (('1 output',[4],[PlantObservable('effluent',['B'])]),('3 outputs',col,OB)):
    ii=[col.index(k) for k in cols]; D=Yo[:,ii]; sg=s[ii]; N=D.size
    q=least_squares(nll,th,args=(cols,sg,D),xtol=1e-13,ftol=1e-13); J_=jac(q.x,cols); H=np.einsum('tca,c,tcb->ab',J_,1/sg**2,J_); sd=np.sqrt(np.diag(np.linalg.inv(H))); 
    for meth in ('gauss_newton',): c=p.calibrate(jnp.asarray(D),tj,P,observables=obs,y0=y0,t_span=(0.,2.),loss='nll',priors=None,sigma=jnp.asarray(sg),laplace=LaplaceConfig(method=meth)); out(f'{tag} sigma given {meth}',c,sd*np.exp(q.x),ci=[np.exp(a+1.959964*b*np.array([-1,1])) for a,b in zip(q.x,sd)]); print('    hand fit',np.exp(q.x))
    c=p.calibrate(jnp.asarray(D),tj,P,observables=obs,y0=y0,t_span=(0.,2.),loss='nll',priors=None,sigma='estimate',laplace=LaplaceConfig(method='gauss_newton'))
    # hand: ML with concentrated likelihood sum N_j/2 ln RSS_j, refined by IRLS
    x=q.x
    for _ in range(80):
        R=sim(np.exp(x))[:,cols]-D; sh=np.sqrt((R**2).mean(0)); x=least_squares(nll,x,args=(cols,sh,D),xtol=1e-13,ftol=1e-13).x
    J_=jac(x,cols); Fj_=np.einsum('tca,tcb->cab',J_,J_)/sh[:,None,None]**2; cv=np.linalg.inv(Fj_.sum(0)); pj=np.einsum('ab,cba->c',cv,Fj_); nu=7-pj; G=Fj_*(nu/7)[:,None,None]; cv=np.linalg.inv(G.sum(0)); sd=np.sqrt(np.diag(cv)); shares=np.einsum('ia,jab,ib->ij',cv,G,cv); dof=np.diag(cv)**2/(shares**2/nu).sum(1)
    out(f'{tag} sigma estimated',c,sd*np.exp(x),ci=[np.exp(a+T.ppf(.975,d)*b*np.array([-1,1])) for a,b,d in zip(x,sd,dof)]); print('    hand fit',np.exp(x),'sigma_hat',sh,'GOT',np.asarray(c.sigma_estimate).ravel(),'hand dof',dof,'uncorrected std (0.6.0)',np.sqrt(np.diag(np.linalg.inv(Fj_.sum(0))))*np.exp(x))
    if tag=='1 output': print('    textbook sqrt(RSS/(N-p)):',np.sqrt((R**2).sum()/(N-2)*np.diag(np.linalg.inv(np.einsum('tca,tcb->ab',J_,J_))))*np.exp(x))
    for lab,sgm in (('given',jnp.asarray(sg)),('estimate','estimate')):
        w=(1.96*np.array(sd)[0]); g=np.exp(np.linspace(x[0]-2.2*w,x[0]+2.2*w,13)); r=plant_profile_likelihood(p,jnp.asarray(D),tj,P,grid=g,profile_param='chain3.r1.k1',observables=obs,y0=y0,t_span=(0.,2.),loss='nll',priors=None,sigma=sgm)
        def pl(a):
            f=(lambda b:.5*(nll(np.array([a,b]),cols,sg,D)**2).sum()) if lab=='given' else (lambda b:.5*7*np.log(((sim(np.exp([a,b]))[:,cols]-D)**2).mean(0)).sum())
            return minimize_scalar(f,bounds=(x[1]-2,x[1]+2),method='bounded',options=dict(xatol=1e-9)).fun
        mn=minimize_scalar(pl,bounds=(x[0]-.5,x[0]+.5),method='bounded',options=dict(xatol=1e-8)); 
        de=1.92 if lab=='given' else (.5*N*np.log1p(T.ppf(.975,N-2)**2/(N-2)) if tag=='1 output' else r.delta)
        def cr(s_):
            try: return float(np.exp(brentq(lambda a:pl(a)-mn.fun-de,mn.x,mn.x+s_*1.5)))
            except ValueError: return None
        print(f'  profile {tag} {lab}: delta GOT',r.delta,'RIGHT',de,'ci GOT',r.ci,'RIGHT',(cr(-1),cr(1)))
