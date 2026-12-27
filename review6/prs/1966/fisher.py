exec(open("1966/pre.py").read()); from aquakin.plant import plant_fisher_information as F,plant_profile_likelihood as L; from aquakin import *; import inspect; print(inspect.signature(F))
p=b1(plain,288.15,use_takacs=False); K="asm1.muH"; t=np.linspace(0,.3,5)[1:]; te=jnp.asarray(t); O=[Observable("tank5.out",["SNH"])] if "Observable" in globals() else [("tank5.out",["SNH"])]
for m in("forward","reverse"): W("fisher "+m,lambda:F(p,[("tank5.out",["SNH"])],te,[K],t_span=(0.,.3),sigma=.5,mode=m),1)
Z=np.asarray(p.solve((0.,.3),te).C_named("tank5","SNH"))
