import cure,scope
from why import why; from scope import *
g=np.random.default_rng(4)
for n,k in(("precipitation_metal_phosphate_bounded",12),("precipitation_metal_phosphate",12),("precipitation_struvite_calcite",6)):
    m=load_model(n); d=np.asarray(m.default_concentrations()); te=jnp.asarray(5.*np.array([1e-4,1e-3,.01,.05,.2,.5,1.])); p=m.default_parameters()
    for i in range(k):
        C=d*10**g.uniform(-2,1,d.size); C[g.random(d.size)<.25]=0.
        if "metal" in n: C[1]=g.choice([0.,3.])*g.random()
        c=m.default_conditions().with_(pH=float(g.uniform(5.5,8.5))); C=jnp.asarray(C)
        if (n[14:],i) not in(("metal_phosphate_bounded",8),("metal_phosphate_bounded",9),("metal_phosphate",6),("metal_phosphate",5),("struvite_calcite",3)): continue
        print(n,i,"C0",np.round(np.asarray(C),5),"pH",float(c.fields["pH"][0]))
        why(f"batch {n[14:]} #{i}",lambda:((lambda rt,at,per:BatchReactor(m,c,settings=SolverSettings(rtol=rt,atol=at,integrator=IC(max_steps=60000,persistent_newton=per))).solve(C,(0.,5.),te,params=p).C),(lambda rt:BatchReactor(m,c,settings=SolverSettings(rtol=rt)).atol)),((1e-4,None),(1e-4,1e-3)))
