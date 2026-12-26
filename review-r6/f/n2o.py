import sys,warnings,numpy as np,jax.numpy as jnp,aquakin; warnings.simplefilter("ignore")
m=aquakin.load_model("asm3_2step_n2o"); r=aquakin.BatchReactor(m,aquakin.OperatingConditions(T=293.15,pH=7.5)); C0=m.default_concentrations()
if sys.argv[1]=="save":
    s=r.solve(C0,t_span=(0,.02),t_eval=jnp.array([0,.01,.02])); f=m.species_index["SNO2"]; t=jnp.array([.005,.01,.02])
    y=r.solve(C0,t_span=(0,.02),t_eval=t).C[:,[f]]*1.0
    res=aquakin.calibrate(r,C0,y,t,["muNOB"],observed_species=["SNO2"],sigma=.01,laplace=False); res.save("fits/n2o"); print(res.params.shape)
    print(dict(zip(m.species,np.round(np.asarray(r.solve(C0,params=res.params,t_span=(0,.02),t_eval=jnp.array([.02])).C[-1]),3))))
    print(m.parameters)
else:
    res=aquakin.load_calibration("fits/n2o"); print(res.params.shape,m.n_params)
    for lab,p in (("default",m.default_parameters()),("old",res.params)):
        try: print(lab,dict(zip(m.species,np.round(np.asarray(r.solve(C0,params=p,t_span=(0,.02),t_eval=jnp.array([.02])).C[-1]),3))))
        except Exception as e: print(lab,repr(e)[:400])
    try: print("dCdt",m.dCdt(C0,res.params,{"T":jnp.array([293.15]),"pH":jnp.array([7.5])},0)-m.dCdt(C0,m.default_parameters(),{"T":jnp.array([293.15]),"pH":jnp.array([7.5])},0))
    except Exception as e: print(repr(e)[:300])
    print(m.parameters)
