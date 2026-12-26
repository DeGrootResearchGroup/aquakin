from common import *
m=load(); print(m.param_index, m.time_unit, m.species)
r=aquakin.BatchReactor(m,m.default_conditions(),settings=TIGHT)
t=np.linspace(.5,20,8)
s=r.solve(np.array([10.,1,0]),t_span=(0,20.),t_eval=t)
print(abs(np.asarray(s.C)-chain(t,(.5,.3,.1),(10,1,0))).max())
