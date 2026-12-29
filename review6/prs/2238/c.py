exec(open("2238/a.py").read().split("PC=aquakin")[0]); PC=aquakin.PriorConfig
g=np.linspace(.07,.14,15)
def prof(tag,obs,free,grid,**kw):
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); 
    try: p=aquakin.profile_likelihood(R,C0,obs,T,free,profile_param="k1",grid=grid,optimizer=aquakin.OptimizerConfig(n_starts=1),**{**E,**kw}); print(f"{tag:46}","delta %.4f"%p.delta,"ci",p.ci,{str(x.message)[:60] for x in w if "coarse" in str(x.message)},flush=True)
    except Exception as e: print(tag,type(e).__name__,str(e)[:160])
prof("cancel",1-(A+W)[:,None],["k1","k2","k3"],g,observation_fn=lambda C,p:jnp.stack([C[1]+C[2]+C[3]]))
prof("k1 only",(A+W)[:,None],["k1"],g,observed_species=["A"])
nz=1e-6; h=np.linspace(.1-1.2e-7,.1+1.2e-7,15)
prof("near exact A, k3 unseen with prior sd .2",(A+W*nz)[:,None],["k1","k3"],h,observed_species=["A"],priors=PC(use_model=False,extra={"k3":(.2,.2)}))
prof("near exact A, noisy B, k2",np.column_stack([A+W*nz,B+W2*40]),["k1","k2"],h,observed_species=["A","B"])
def onk2(tag,q):
  p=aquakin.profile_likelihood(R,C0,np.column_stack([A+W*nz,B+W2*q]),T,["k1","k2"],profile_param="k2",grid=np.geomspace(.001,2,25),optimizer=aquakin.OptimizerConfig(n_starts=1),observed_species=["A","B"],**E); print(tag,"delta",p.delta,p.ci,flush=True)
for q in (10.,40.): onk2(f"profile of k2, B noise {.02*q}",q)
