import aquakin,numpy as np
m=aquakin.load_model('uv_h2o2'); r=aquakin.BatchReactor(m,m.default_conditions()); s=r.solve(m.default_concentrations(),t_span=(0.,300.),t_eval=np.array([0.,300.])) 
print(aquakin.__file__,{k:float(np.asarray(s.C)[-1][i]) for k,i in m.species_index.items()})
