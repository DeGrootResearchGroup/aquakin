exec(open("2259/a.py").read().split("# 1 profile a rate")[0])
M2="""
model: {name: share, version: "1.0", description: "Two pools, share f and 1-f, form one measured product."}
species:
  - {name: U, units: g/m3, default_concentration: 0.0}
  - {name: V, units: g/m3, default_concentration: 0.0}
  - {name: P, units: g/m3, default_concentration: 0.0}
reactions:
  - name: one
    rate: "kS * (f - [U])"
    parameters: {kS: {value: 0.5, units: "1/d", bounds: [0.005, 20.0], transform: positive_log}, f: {value: 0.4, units: "g/m3", bounds: [0.01, 0.99]}}
    stoichiometry: {U: 1, P: 1}
  - name: two
    rate: "kX * (one.f*0 + 1.0 - [V])"
    parameters: {kX: {value: 0.1, units: "1/d", bounds: [0.005, 20.0], transform: positive_log}, w: {value: 0.6, units: "g/m3", bounds: [0.01, 0.99]}}
    stoichiometry: {V: 1, P: 1}
"""
M2=M2.replace('"kX * (one.f*0 + 1.0 - [V])"','"kX * (w - [V])"')
f=Path(tempfile.mkdtemp())/"share.yaml"; f.write_text(M2); m2=aquakin.load_model_from_file(f)
p=Plant("two",time_unit="d"); p.add_unit(CSTRUnit("t",m2,1e6,["in"])); p.add_influent("f",m2.influent({},Q=1.),to="t.in"); y=jnp.zeros(3); n=p.parameter_names(); g=lambda s:[x for x in n if x.endswith(s)][0]
kS,kX,F,W=g(".kS"),g(".kX"),g(".f"),g(".w"); print(n[:6])
rr=np.array([_lowest(s) for s in GRID]); rr-=rr.min(); print("plant share f: exhaustive ci",_interp_ci(GRID,rr,1.92),"rise",np.round(rr,2))
bp=[{kS:.5,kX:.1},{kS:.1,kX:.5}]
for k,o in OPT.items():
  if "both" in k: o={**o,"optimizer":OptimizerConfig(starts=bp)}
  show(k,lambda:plant_profile_likelihood(p,OBS[:,None],T_OBS,[kS,kX,W],profile_param=F,grid=GRID,sigma=SIGMA,t_span=(0.,36.),y0=y,observables=[("t.out","P")],priors=None,**o))
