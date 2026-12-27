exec(open("1966/pre.py").read()); p=b1(plain,288.15,use_takacs=False); K="asm1.muH"; t=np.linspace(0,.3,5)[1:]; te=jnp.asarray(t); q=p.default_parameters()
W("solve_sensitivity",lambda:p.solve_sensitivity(q,[K],t_span=(0.,.05)),1)
from aquakin.plant import plant_fisher_information as F
k=dict(observables=None)
for m in ("forward","reverse"): W("plant_fisher_information "+m,lambda:F(p,[K],te,target="tank5.out",observed_channels=["SNH"],t_span=(0.,.3),sigma=.5,sensitivity=m),1)
W("fwd through calibrate forward diff",lambda:p.calibrate(np.asarray([[1.]]*4)[:,0],te,[K],target="tank5.out",observed_channels=["SNH"],t_span=(0.,.3),diff=DifferentiationConfig(mode="forward"),optimizer=OptimizerConfig(max_iter=2)),1)
