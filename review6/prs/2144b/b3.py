from common import *
import aquakin,glob
names=sys.argv[1:]
for n in names:
    m=load_model(n); p=m.default_parameters(); C0=m.default_concentrations(); c=m.default_conditions(); T=600. if m.time_unit=="s" else 5.; te=T*np.array([1e-4,1e-3,.01,.1,.5,1.])
    base=np.asarray(BatchReactor(m,c).atol)
    ref=go(lambda:BatchReactor(m,c,settings=SolverSettings(rtol=1e-10,atol=base*1e-4,integrator=IC(max_steps=60000))).solve(C0,(0.,T),jnp.asarray(te),params=p).C)
    if ref[0] is None: ref=go(lambda:BatchReactor(m,c,settings=SolverSettings(rtol=1e-9,atol=base*1e-3,integrator=IC(max_steps=60000,persistent_newton=True))).solve(C0,(0.,T),jnp.asarray(te),params=p).C)
    print(n,"ref",ref[1],f"{ref[2]:.1f}s",flush=True)
    for rt,at in((1e-4,None),(1e-6,None),(1e-8,None),(1e-6,1e-12),(1e-6,1e-2)):
        o=[go(lambda:BatchReactor(m,c,settings=SolverSettings(rtol=rt,atol=at,integrator=IC(x))).solve(C0,(0.,T),jnp.asarray(te),params=p).C) for x in(False,True)]
        A=np.asarray(BatchReactor(m,c,settings=SolverSettings(rtol=rt,atol=at)).atol); line(f"{n} atol {at}",rt,ref[0],*o,A)
