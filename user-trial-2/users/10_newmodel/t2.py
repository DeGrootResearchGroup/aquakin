import aquakin
help(aquakin.TanksInSeries.steady_state)
m=aquakin.load_model_from_file("iron.yaml"); p=m.default_parameters().at[m.param_index["k"]].set(2.0705e14)
full={"FeII":4.0,"O2":9.0,"Alk":100.0,"pH":7.0}
for t in (1e-8,1e-10,1e-12):
    try:
        s=aquakin.TanksInSeries(m,m.default_conditions(),n_tanks=1,residence_time=5000*60.).steady_state(full,params=p,tol=t); f=s.final_named(); print(t,(100-f["Alk"])/(4-f["FeII"]))
    except Exception as e: print(t,type(e).__name__,e)
