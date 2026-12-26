import aquakin, time
m=aquakin.load_model_from_file("iron.yaml"); p=m.default_parameters().at[m.param_index["k"]].set(2.0705e14)
c=m.default_conditions()
full={"FeII":4.0,"O2":9.0,"Alk":100.0,"pH":7.0}
for lab,inl in [("only Fe",{"FeII":4.0}),("Fe,O2,Alk",{"FeII":4.0,"O2":9.0,"Alk":100.}),("full",full)]:
    t0=time.time(); s=aquakin.TanksInSeries(m,c,n_tanks=1,residence_time=754*60.).steady_state(inl,params=p); print(lab,s.final_named(),time.time()-t0)
t0=time.time(); s=aquakin.TanksInSeries(m,c,n_tanks=3,residence_time=251.6*60.).steady_state(full,params=p); print(s.final_named(),time.time()-t0)
print(s.profile_named("FeII"))
C0=m.concentrations(full)
t0=time.time(); s=aquakin.PlugFlowReactor(m,c,n_points=201,length=200.,velocity=1/60.).solve(C0,params=p);print(s.C_named("FeII")[[0,100,158]],time.time()-t0)
s=aquakin.TanksInSeries(m,c,n_tanks=1,residence_time=754.).steady_state(full,params=p); print("754 min entered as is",s.final_named())
