s=open("kg2.py").read().split("for lab,obs in")[0]; exec(s)
r=p.calibrate(jnp.asarray(y)[:,None],jnp.asarray(t),["kgm.k"],observables=[PlantObservable("effluent",["COD"])],observation_units={"COD":"kg/m3"},t_span=(0.,4.)); print("declared kg/m3:",r.params_named)
