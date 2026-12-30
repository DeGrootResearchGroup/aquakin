src=open("2259/a.py").read().replace("[str(x.message)[:80] for x in w if \"x64\" not in str(x.message)][:3]","[str(x.message)[:330] for x in w if 'also fit' in str(x.message) or 'too narrow' in str(x.message)],'converged',''.join('.' if f is None else 'Y' if f.converged else 'n' for f in p.fits)"); exec(src.split("# 1 profile a rate")[0]); W=lambda o,meth:{**o,"optimizer":__import__("dataclasses").replace(o.get("optimizer",OptimizerConfig()),method=meth)}
G=np.geomspace(.03,2.,13)
for meth in ("lbfgsb","gauss_newton"):
  for k in ("default","both starts"):
    show(f"rate {meth} {k}",lambda:aquakin.profile_likelihood(r,jnp.array([.5,.5,0.]),jnp.array(OBS),T_OBS,["one.kS","two.kX"],grid=G,profile_param="one.kS",free_ic=FreeICConfig(["S","X"],bounds=(.01,10.)),observed_species=["P"],loss="nll",sigma=SIGMA,priors=None,**W(OPT[k],meth)))
def mk():
  p=Plant("two",time_unit="d"); p.add_unit(CSTRUnit("t",m,1e6,["in"])); p.add_influent("f",m.influent({"S":0.,"X":0.},Q=1.),to="t.in"); return p
p=mk(); y=jnp.array([.5,.5,0.]); Yd=(_product(.5,.5,.6,.12)+SIGMA*np.random.default_rng(1).normal(size=T_OBS.size)); G=np.geomspace(.06,1.2,17); nm=[n for n in p.parameter_names() if "kS" in n or "kX" in n]
for meth in ("lbfgsb","gauss_newton"):
  for mi in (None,3): 
    o=OptimizerConfig(method=meth,**({} if mi is None else {"max_iter":mi})); show(f"plant {meth} max_iter {mi}",lambda:plant_profile_likelihood(p,Yd[:,None],T_OBS,nm,profile_param=nm[0],grid=G,sigma=SIGMA,t_span=(0.,36.),y0=y,observables=[("t.out","P")],optimizer=o))
show("plant sigma estimate",lambda:plant_profile_likelihood(p,Yd[:,None],T_OBS,nm,profile_param=nm[0],grid=G,sigma="estimate",t_span=(0.,36.),y0=y,observables=[("t.out","P")]))
