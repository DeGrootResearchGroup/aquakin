exec(open("2265/c.py").read().split("for rt in (1e-2")[0]); from collections import Counter
k=[p for p in z.parameters][0] if hasattr(z,"parameters") else "z.k"; r=aquakin.BatchReactor(z,C); t=np.linspace(5,50,6); D=np.stack([1-.1*t],1)
run("calibrate, best fit ends at -4",lambda:aquakin.calibrate(r,c,D,t,["z.k"],observed_species=["A"]))
run("profile/sensitivity",lambda:r.solve_sensitivity(c,q,(0.,50.),t))
run("monte carlo batched",lambda:aquakin.monte_carlo(lambda x:r.solve(c,(0.,50.),T,params=q*x[0]).C[-1],[aquakin.Uniform(.9,1.1)] if hasattr(aquakin,"Uniform") else {"a":(.9,1.1)},n_samples=8))
run("monte carlo one by one",lambda:aquakin.monte_carlo(lambda x:r.solve(c,(0.,50.),T,params=q*x[0]).C[-1],[aquakin.Uniform(.9,1.1)] if hasattr(aquakin,"Uniform") else {"a":(.9,1.1)},n_samples=8,batched=False))
from aquakin.integrate.particle import Track,ParticleTrackReactor
tk=lambda:Track(np.linspace(0,50,5),{"T":np.full(5,293.15)})
try: tr1=tk()
except Exception as e: print("Track",e); tr1=None
if tr1: run("particle track",lambda:ParticleTrackReactor(z,tr1).solve(c)); run("ensemble",lambda:aquakin.integrate_ensemble(z,{0:tr1,1:tr1},lambda *a:c,q))
run("plug flow",lambda:aquakin.PlugFlowReactor(z,aquakin.SpatialConditions.uniform(5,T=293.15),length=50.,velocity=1.).solve(c) if 1 else 0)
run("dispersed",lambda:aquakin.DispersedFlowReactor(z,C,aquakin.AxialGeometry(50.,5),1.,dispersion_number=1.).solve(c,(0.,500.),inlet=c))
# CFD loop: seconds a step with and without the check; how often a person sees the warning
from aquakin.integrate.cfd import CFDReactor; import aquakin.integrate.cfd as cf
a=aquakin.load_model("ozone_bromate"); n=20000; R=CFDReactor(a); X=np.tile(np.asarray(a.default_concentrations()),(n,1)); dc=a.default_conditions(); co={k:np.full(n,float(np.ravel(v)[0])) for k,v in dc.fields.items()}
R.step(X,co,.1); ch=cf.check_saved_states
def tm(): 
  t=time.time(); [R.step(X,co,.1) for _ in range(5)]; return (time.time()-t)/5
for i in range(2):
  cf.check_saved_states=ch; u=tm(); cf.check_saved_states=lambda *a,**k:None; v=tm(); print("CFD 20,000 cells, s a step with",round(u,3),"without",round(v,3))
cf.check_saved_states=ch; R=CFDReactor(z); rng=np.random.default_rng(0)
with warnings.catch_warnings(record=True) as w:
  warnings.simplefilter("default"); Y=np.tile([1.,0.],(50,1))
  for s in range(40): Y=np.maximum(np.asarray(R.step(np.abs(Y)*rng.uniform(.5,1,(50,1)),{"T":np.full(50,293.15)},8.)),0)
  print("CFD loop of 40 steps, default filter: shown",len([x for x in w if issubclass(x.category,NW)]),"times",[str(x.message)[:110] for x in w][:2])
