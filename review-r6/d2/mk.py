import aquakin,numpy as np
m=aquakin.load_model_from_file('proj/models/ozone_demand.yaml')
rng=np.random.default_rng(0)
for n,o in(('run1',50.),('run2',100.)):
    r=aquakin.BatchReactor(m,m.default_conditions())
    C0=m.concentrations({'O3':o,'D':12.,'M':800.},base='defaults')
    t=np.array([2,5,10,20,60,200,600,1200.])
    s=r.solve(C0,t_span=(0,1200.),t_eval=t)
    y=np.asarray(s.C_named('O3'))+rng.normal(0,.3,len(t))
    # run1 in model units; run2 in min and mmol/L
    if n=='run1': open('proj/studies/ozone_fit/run1.csv','w').write('t,O3\n'+''.join(f'{a},{b}\n' for a,b in zip(t,y)))
    else: open('proj/studies/ozone_fit/run2.csv','w').write('t [min],O3 [mmol/L]\n'+''.join(f'{a/60},{b/1000}\n' for a,b in zip(t,y)))
print(m.time_unit,m.summary()[:900])
