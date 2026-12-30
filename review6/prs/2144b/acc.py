# accuracy and speed with the option: shipped reactors and plants, against a tight default solve; error in units of the solve's own tolerance
import warnings,sys,time; warnings.simplefilter("ignore")
import aquakin,jax,jax.numpy as jnp,numpy as np; from aquakin import *
I=IntegratorConfig; ON=I(reuse_jacobian=True,max_steps=200000); OF=I(max_steps=200000); R=np.random.default_rng(0)
def err(y,t,rt,at): t=np.asarray(t); y=np.asarray(y); w=np.asarray(at)+rt*np.abs(t).max(0); return float(np.abs((y-t)/w).max())
for name,T in (("asm1",2.),("asm2d",2.),("asm3",2.),("asmn_n2o",2.),("adm1",20.),("ozone_bromate",600.),("uv_h2o2",600.),("wats_sewer",.5),("asm3_biop",2.),("precipitation_struvite_calcite",3600.),("precipitation_metal_phosphate",3600.)):
  m=aquakin.load_model(name); c=m.default_concentrations(); te=np.linspace(T/20,T,12); W={}
  for rt in (1e-4,1e-6,1e-8):
    o={}
    for l,i in (("off",OF),("on",ON)):
      r=BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=rt,integrator=i)); E=[]; F=0
      for s in range(6):
        c0=c*jnp.asarray(R.uniform(.3,2,c.shape)) if 0 else c*jnp.asarray(np.random.default_rng(s).uniform(.3,2,c.shape))
        if (s,"t") not in W:
          try: W[s,"t"]=np.asarray(BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=1e-11,integrator=I(order=5,max_steps=400000))).solve(c0,(0.,T),te).C)
          except Exception as e: W[s,"t"]=None
        if W[s,"t"] is None: continue
        try: E.append(err(r.solve(c0,(0.,T),te).C,W[s,"t"],rt,r.atol))
        except Exception as e: F+=1; 
      o[l]=(f"worst {max(E):.2g} median {np.median(E):.2g}" if E else "none")+(f" FAILED {F}" if F else "")
    print(f"{name:32s} rtol {rt:g} off: {o['off']:32s} on: {o['on']}",flush=True)
  jax.clear_caches()
