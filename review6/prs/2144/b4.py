from common import *
from b1fn import ref
m=load_model_from_file("lv.yaml"); p=m.default_parameters(); C0=jnp.array([1.,1.,1.])
T=300.; te=np.linspace(3,T,100); r=ref(m,p,np.asarray(C0),T,te)
for rt,at in((1e-4,None),(1e-6,None),(1e-8,None),(1e-8,1e-8),(1e-6,1e-6)):
    o=[go(lambda:BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=rt,atol=at,integrator=IC(x))).solve(C0,(0.,T),jnp.asarray(te),params=p).C) for x in(False,True)]
    line(f"Lotka-Volterra 45 cycles atol {at}",rt,r,*o,np.asarray(BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=rt,atol=at)).atol))
