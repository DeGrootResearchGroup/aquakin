"""The plant profile takes the same threshold: k2 is not seen by effluent A."""
s=open("sweep_plant.py").read().split("for sig,pri,ic,tr in")[0]; exec(s)
kw=dict(loss="nll",sigma="estimate",transforms={n:"positive_log" for n in N},optimizer=aquakin.OptimizerConfig(method="gauss_newton",tol=1e-8),target="tank",observed_channels=["A"])
f,w=quiet(pl.calibrate,Y[:,:1],t,N,laplace=aquakin.LaplaceConfig(method="gauss_newton"),**kw); p,w2=quiet(plant_profile_likelihood,pl,Y[:,:1],t,N,grid=np.linspace(.1,.4,13),profile_param=N[0],**kw)
rise=lambda nu:3*np.log1p(stats.t.ppf(.975,nu)**2/nu); print(w,f.degrees_of_freedom,"delta",p.delta,"right",rise(5),"ci",p.ci,"laplace",f.intervals()[N[0]])
