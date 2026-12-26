import aquakin, numpy as np, time
m=aquakin.load_model_from_file("iron.yaml"); print(m.check_units(),aquakin.units_coverage(m),m.check_conservation())
J=[(6.7,"jar_pH6.7.csv"),(7.1,"jar_pH7.1.csv")]
D=[np.genfromtxt(f,delimiter=",",names=True) for _,f in J]
C0=[m.concentrations({"pH":p,"FeII":d["FeII_mg_per_L"][0]}) for (p,_),d in zip(J,D)]
r=aquakin.BatchReactor(m,m.default_conditions())
kw=dict(observed_species=["FeII"],time_unit="min",loss="nll",sigma="estimate")
obs=[d["FeII_mg_per_L"] for d in D]; t=[d["time_min"] for d in D]
for lab,kk in [("C0 fixed at first reading",{}),("C0 fitted",dict(free_ic=aquakin.FreeICConfig(["FeII"],bounds=(1,10)),laplace=aquakin.LaplaceConfig(method="gauss_newton",include_ic=True)))]:
    t0=time.time(); f=aquakin.calibrate(r,C0,obs,t,["k"],**kw,**kk)
    print(lab,time.time()-t0,"s",f.converged,f.message); print(f.params_named,f.params_named_std,f.sigma_estimate,f.intervals(),f.degrees_of_freedom,f.at_bound)
    if kk: print(f.ic_named,f.ic_named_std)
# each jar alone
for i in (0,1):
    f1=aquakin.calibrate(r,C0[i],obs[i],t[i],["k"],**kw,**kk); print(J[i],f1.converged,f1.params_named,f1.params_named_std,f1.ic_named)
print(f)
for i in (0,1):
    s=r.solve(f.C0_fitted[i],t_span=(0,t[i][-1]),t_eval=t[i],params=f.params,time_unit="min")
    print(np.round(np.c_[t[i],obs[i],s.C_named("FeII"),s.C_named("O2")],3))
