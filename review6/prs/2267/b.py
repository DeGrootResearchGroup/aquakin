# an ordinary activated sludge plant, one region: does either warning appear, and how often does a fit say it did not finish
src=open("2267/a.py").read().split("W=lambda o")[0]; exec(src)
exec(open("2251/a.py").read().split("if __name__")[0]); p=mk(); y=p.initial_state(); T=np.linspace(.1,2.,8); n=[[k for k in p.parameter_names() if k.endswith(s)][0] for s in ("muH","muA","kh")]; q=p.default_parameters(); s=p.solve((0.,2.),t_eval=T,y0=y); I=["SNH","SNO","SS"]; D=np.asarray(s.stream("clar.overflow").C)[:,[m.species_index[i] for i in I]]
for noise in (.02,.2):
  Z=D*(1+noise*np.random.default_rng(0).normal(size=D.shape)); sg=noise*D.mean(0)+1e-3
  for who,(lo,hi) in {n[1]:(.5,2.),n[2]:(.3,3.)}.items():
    v=float(q[p.parameter_index(who)])
    for meth in ("lbfgsb","gauss_newton"): show(f"asm1 {who} noise {noise} {meth}",lambda:plant_profile_likelihood(p,Z,T,n,profile_param=who,grid=v*np.geomspace(lo,hi,9),sigma=sg,t_span=(0.,2.),y0=y,observables=[("clar.overflow",I)],optimizer=OptimizerConfig(method=meth)))
