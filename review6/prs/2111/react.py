from common import *
M=['asm1','asm2d_chemp','asm3_2step_n2o','adm1','ozone_bromate','uv_h2o2','wats_sewer','precipitation_struvite_calcite','precipitation_metal_phosphate_bounded','precipitation_metal_phosphate','asm2d_tud']
sel=sys.argv[1:] or M
for m in sel:
    mod=load_model(m); C0=mod.default_concentrations(); p=mod.default_parameters(); cond=mod.default_conditions()
    T=2.0 if m in('ozone_bromate','uv_h2o2') else 5.0
    if m in('ozone_bromate','uv_h2o2'): T=600.
    for rt in (1e-4,1e-6,1e-10):
        run(f"{m} batch rtol{rt:g}",lambda:BatchReactor(mod,cond,settings=S_(rt)).solve(C0,(0,T),jnp.linspace(0,T,6),params=p).C)
    run(f"{m} batch long",lambda:BatchReactor(mod,cond,settings=S_(1e-6)).solve(C0,(0,1000*T),jnp.linspace(0,1000*T,6),params=p).C)
    run(f"{m} batch atol1e-14 pers",lambda:BatchReactor(mod,cond,settings=S_(1e-8,1e-14,persistent_newton=True)).solve(C0,(0,T),params=p).C)
    R=BatchReactor(mod,cond,settings=S_(1e-6))
    run(f"{m} batch grad",lambda:jax.grad(lambda q:jnp.sum(jnp.square(R.solve(C0,(0,T),params=q).C[-1])))(p))
    run(f"{m} batch sens",lambda:R.solve_sensitivity(C0,(0,T),params=p,sens_params=list(mod.parameters)[:3])[1])
save("react_"+sel[0])
