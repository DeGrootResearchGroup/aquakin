exec(open("2259/a.py").read().split("# 1 profile a rate")[0])
# a plant with the two pools in one closed-ish tank: both rates free, S0 given by the start. Profile one.kS
def mk():
  p=Plant("two",time_unit="d"); p.add_unit(CSTRUnit("t",m,1e6,["in"])); p.add_influent("f",m.influent({"S":0.,"X":0.},Q=1.),to="t.in"); return p
p=mk(); y=jnp.array([.5,.5,0.]); Yd=(_product(.5,.5,.6,.12)+SIGMA*np.random.default_rng(1).normal(size=T_OBS.size)); G=np.geomspace(.06,1.2,11)
rr=ref(lambda k,q:(_product(.5,.5,k,q[0])-Yd)/SIGMA,G,[(a,) for a in (.03,.1,.6,2.)],(.005,),(20,)); nm=[n for n in p.parameter_names() if "kS" in n or "kX" in n]; print("plant kS: exhaustive ci",_interp_ci(G,rr,1.92),"rise",np.round(rr,2),nm)
bp=[{nm[0]:.6,nm[1]:.12},{nm[0]:.12,nm[1]:.6}]
for k,o in OPT.items():
  if "both" in k: o={**o,"optimizer":OptimizerConfig(starts=bp)}
  show(k,lambda:plant_profile_likelihood(p,Yd[:,None],T_OBS,nm,profile_param=nm[0],grid=G,sigma=SIGMA,t_span=(0.,36.),y0=y,observables=[("t.out","P")],**o))
