from common import *
from b1fn import ref
m=load_model_from_file("rob.yaml"); p=m.default_parameters(); C0=m.default_concentrations()
for T in(1e4,1e6,1e9):
    te=np.geomspace(1e-3,T,40); r=ref(m,p,np.asarray(C0),T,te)
    for rt,at in((1e-4,1e-4),(1e-4,1e-2),(1e-6,1e-6),(1e-6,1e-5),(1e-6,1e-4),(1e-6,1e-3),(1e-8,1e-8),(1e-8,1e-7),(1e-8,1e-6),(1e-8,1e-5),(1e-8,1e-4)):
        o=[go(lambda:BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=rt,atol=at,integrator=IC(x))).solve(C0,(0.,T),jnp.asarray(te),params=p).C) for x in(False,True)]
        line(f"rob T={T:g} atol {at:.0e}",rt,r,*o,at)
