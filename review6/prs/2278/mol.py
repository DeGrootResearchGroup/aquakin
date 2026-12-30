# models in mol/L with very small species: dispersed-flow steady state against a long solve, from several starts
import warnings; warnings.simplefilter("ignore")
import aquakin,numpy as np,jax.numpy as jnp
for name,L,V in (("uv_h2o2",60.,1.),("ozone_bromate",300.,1.)):
  m=aquakin.load_model(name); c=m.default_concentrations(); r=aquakin.DispersedFlowReactor(m,m.default_conditions(),aquakin.AxialGeometry(L,12),V,dispersion_number=.1); e=np.asarray(r.solve(c,(0.,20*L),inlet=c).profile)[-1]
  print(name,"least species in the last cell",sorted((float(v),s) for v,s in zip(e[-1],m.species))[:3])
  for k in (1.,1e-6,1e3):
    g=np.maximum(np.asarray(c),1e-12)*k; s=r.steady_state(c,guess=g); a=np.asarray(s.profile)[-1]; print("  start x",k,"conv",bool(s.converged),int(s.iterations),"worst relative difference by species",{q:float(f"{np.max(np.abs(a[:,i]-e[:,i])/(np.abs(e[:,i])+1e-30)):.1e}") for i,q in enumerate(m.species)},flush=True)
