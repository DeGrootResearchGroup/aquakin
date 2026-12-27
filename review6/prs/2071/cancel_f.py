import faulthandler; faulthandler.dump_traceback_later(120)
"""B+C+D is measured (all of A's product): k1 is seen, k2 and k3 only move matter between the three. RIGHT: degrees of freedom of k1 = n-1. Then a sensor A + eps*B, which sees k2 barely; then units and tolerances."""
from cases import *
from aquakin.integrate import profile as P
yy=lambda n:(A(T[:n])+W[:n])[:,None]; m=lambda C,pr:jnp.stack([C[1]+C[2]+C[3]])
def full(lab,r,obs,t,free,**kw):
    for me in('gauss_newton','fd'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); o=np.argsort(t); f=aquakin.calibrate(r,kw.get('C0',r.model.default_concentrations()),np.asarray(obs)[o],np.asarray(t)[o],free,**{**E,'laplace':LaplaceConfig(method=me),**{k:v for k,v in kw.items() if k!='C0'}})
        i=f._noise_information; print(TREE,lab,me,'dof',{k:round(float(v),4) for k,v in f.degrees_of_freedom.items()},'H diagonal',np.array2string(np.diag(np.atleast_2d(f.hessian)) if getattr(f,'hessian',None) is not None else np.array([np.nan]),precision=2),flush=True)
w=sys.argv[1]; sys.argv=['x']
if w=='c':
    full('cancelled',rc,1-yy(5),T[:5],['k1','k2','k3'],observation_fn=m)
    for rt in(1e-4,1e-8,1e-10): run(f'cancelled, solver rtol {rt}',aquakin.BatchReactor(c,c.default_conditions(),settings=SolverSettings(rtol=rt,atol=rt*1e-3)),1-yy(5),T[:5],['k1','k2'],rise(5,4),observation_fn=m)
if w=='eps':
    for e in(1e-1,1e-2,1e-3,1e-5,1e-7,1e-9,1e-12,0.): run(f'A + {e}*B',rc,yy(5),T[:5],['k1','k2'],None,observation_fn=lambda C,pr,e=e:jnp.stack([C[0]+e*C[1]]))
if w=='units':
    for f in(1e-6,1.,1e6): run(f'amounts x {f}, k2 unseen',aquakin.BatchReactor(c,c.default_conditions(),settings=SolverSettings(rtol=1e-6,atol=1e-9*f)),yy(5)*f,T[:5],['k1','k2'],rise(5,4),observed_species=['A'],C0=c.default_concentrations()*f)
    for rt in(1e-3,1e-5,1e-9): run(f'k2 unseen, rtol {rt}',aquakin.BatchReactor(c,c.default_conditions(),settings=SolverSettings(rtol=rt,atol=rt*1e-3)),yy(5),T[:5],['k1','k2'],rise(5,4),observed_species=['A'])
    for rt in(1e-3,1e-5,1e-9): run(f'sum k1+k2, rtol {rt}',aquakin.BatchReactor(s2,s2.default_conditions(),settings=SolverSettings(rtol=rt,atol=rt*1e-3)),(np.exp(-T[:5]/8)+W[:5])[:,None],T[:5]/8,['A_to_B.k1','A_to_B.k2'],rise(5,4),observed_species=['A'],g=np.linspace(.2,.9,15),optimizer=OptimizerConfig(n_starts=1,bounds={'A_to_B.k2':(.4,.6)}))

