import aquakin,numpy as np,warnings
from aquakin.plant import Plant,IFASUnit,Aeration
warnings.simplefilter('ignore'); new='v060' not in aquakin.__file__; print(aquakin.__file__)
m=aquakin.load_model('asm1')
for n in (8,4):
  for bi in ((None,) if not new else (None,m.default_concentrations())):
    p=Plant('p'); kw={} if bi is None else {'biofilm_initial':bi}
    p.add_unit(IFASUnit(name='t',model=m,volume=1000.,input_port_names=['inlet'],specific_surface_area=500.,fill_fraction=.4,biofilm_thickness=5e-4,n_layers=n,conditions=dict(m.condition_defaults()),aeration=Aeration(kla=240.0) ,**kw))
    p.add_influent('feed',m.influent({'SS':70.,'XS':200.,'XB_H':30.,'SNH':30.,'SALK':7.,'SO':0.},Q=3000.),to='t')
    s=p.solve(t_span=(0.,5.),t_eval=np.array([0.,5.])); st=p.stream(s,'t'); r=p.steady_state()
    print('layers',n,'initial','default' if bi is None else 'model.default_concentrations()','day 5 SNH,SNO',[float(st.C[-1][m.species_index[k]]) for k in('SNH','SNO')],'steady',bool(r.converged),float(r.state[m.species_index['SNH']]))
