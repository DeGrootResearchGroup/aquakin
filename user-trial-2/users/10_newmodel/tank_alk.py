import aquakin, jax.numpy as jnp
m=aquakin.load_model_from_file("iron.yaml"); p=m.default_parameters().at[m.param_index["k"]].set(2.0705e14)
c=m.default_conditions(); full={"FeII":4.0,"O2":9.0,"Alk":100.0,"pH":7.0}
def bal(lab,s):
    f=s.final_named(); r=4-f["FeII"]
    print(f"{lab:30s} Fe {f['FeII']:.6f} dAlk/dFe {(full['Alk']-f['Alk'])/r:.5f} (1.79228) dO2sup/dFe {f['O2_supplied']/r:.5f} FeOH3/dFe {f['FeOH3']/r:.5f} (1.91364)")
for n in (1,2,3,8):
  for tau in (100,755,5000):
    bal(f"n={n} tau={tau}",aquakin.TanksInSeries(m,c,n_tanks=n,residence_time=tau*60.).steady_state(full,params=p))
r=aquakin.TanksInSeries(m,c,n_tanks=1,residence_time=755*60.)
s=r.solve(m.concentrations(full),(0,755*60*30.),jnp.array([755*60*30.]),inlet=full,params=p); bal("n=1 dynamic to 30 tau",s)
