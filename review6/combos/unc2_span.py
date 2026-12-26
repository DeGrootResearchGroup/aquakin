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
s=np.array([.5,.3,.8]); rng=np.random.default_rng(3); Yo=sim([2.,1.])[:,col]+rng.normal(size=(7,3))*s
def hess(f,x,h=1e-3):
    n=len(x); E=np.eye(n)*h; return np.array([[ (f(x+E[a]+E[b])-f(x+E[a]-E[b])-f(x-E[a]+E[b])+f(x-E[a]-E[b]))/(4*h*h) for b in range(n)] for a in range(n)])
# default Laplace (the full Hessian), one output, given and estimated noise; then with a fitted initial pool
D=Yo[:,[1]]; res=lambda x:(sim(np.exp(x[:2]),np.exp(x[2]) if len(x)>2 else 20.)[:,[4]]-D)
OBS=[PlantObservable('effluent',['B'])]
for ic in (False,True):
    x0=np.log([2.,1.]+([20.] if ic else [])); q=least_squares(lambda x:(res(x)/.3).ravel(),x0,xtol=1e-14,ftol=1e-14,gtol=1e-14).x; N=7; n=len(q)
    kw=dict(free_ic=FreeICConfig(species=['t1.A'])) if ic else {}
    for sg in ('given','estimate'):
        f=(lambda x:.5*((res(x)/.3)**2).sum()) if sg=='given' else (lambda x:.5*N*np.log((res(x)**2).mean()))
        H=hess(f,q); full=np.linalg.inv(H)*(1 if sg=='given' else N/(N-n)); held=np.linalg.inv(H[:2,:2])*(1 if sg=='given' else N/(N-n))
        for inc in ((False,True) if ic else (False,)):
            c=p.calibrate(jnp.asarray(D),tj,P,observables=OBS,y0=y0,t_span=(0.,2.),loss='nll',priors=None,sigma=jnp.array([.3]) if sg=='given' else 'estimate',laplace=LaplaceConfig(include_ic=True) if inc else True,**kw)
            R=(full if inc or not ic else held); print('ic' if ic else '  ',sg,'include_ic' if inc else '','std GOT',[c.params_named_std[k] for k in P],'RIGHT',list(np.sqrt(np.diag(R))[:2]*np.exp(q[:2])),'dof',getattr(c,'degrees_of_freedom',None),'fit',[c.params_named[k] for k in P],'hand',np.exp(q),'ic std',getattr(c,'ic_named_std',None), np.sqrt(full[2,2])*np.exp(q[2]) if ic else '')
