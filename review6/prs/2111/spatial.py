from common import *
m=load_model("asm1"); c=m.default_conditions(); C0=m.default_concentrations(); p=m.default_parameters()
sol=jnp.array([s.startswith("S") for s in m.species])
for rt in(1e-4,1e-6):
    B=BiofilmReactor(m,c,n_layers=5,thickness=5e-4,area_per_volume=300.,diffusivity=1e-4,boundary_layer=1e-4,soluble_mask=sol,fixed_mask=~sol,settings=S_(rt))
    y=jnp.broadcast_to(C0,(6,m.n_species))
    run(f"biofilm {rt:g}",lambda:B.solve(y,(0.,5.),params=p).C); run(f"biofilm long {rt:g}",lambda:B.solve(y,(0.,500.),params=p).C)
    run(f"biofilm grad {rt:g}",lambda:jax.grad(lambda q:jnp.sum(B.solve(y,(0.,2.),params=q).C[-1]**2))(p))
    D=DispersedFlowReactor(m,c,AxialGeometry(length=50.,n_cells=15) if 'n_cells' in AxialGeometry.__dataclass_fields__ else AxialGeometry(50.,15),velocity=100.,dispersion=200.,inlet=C0,settings=S_(rt))
    run(f"dispersed {rt:g}",lambda:D.solve(C0*0.5,(0.,5.),params=p).C)
    for mm in("ozone_bromate","asm1"):
        q=load_model(mm); R=PlugFlowReactor(q,SpatialConditions.uniform(20,**{k:float(v[0]) for k,v in q.default_conditions().fields.items()}),n_points=20,length=10.,velocity=.05 if mm!="asm1" else 10.,settings=S_(rt))
        run(f"pfr {mm} {rt:g}",lambda:R.solve(q.default_concentrations(),params=q.default_parameters()).C)
        run(f"pfr {mm} grad {rt:g}",lambda:jax.grad(lambda z:jnp.sum(R.solve(q.default_concentrations(),params=z).C[-1]**2))(q.default_parameters()))
save("spatial")
