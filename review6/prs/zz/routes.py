"""Refusal by each way in, and reasonable values by the same ways; saved plants of 0.6.0; loops' setpoints solved."""
src=open("fit.py").read(); exec(src[:src.index('C="clar.capture')])
import shutil,tempfile,yaml,inspect
from aquakin.study import run_study
t("SetpointSplitter constructor, pump -5",lambda:SetpointSplitter("s",m,{"x":-5.},remainder_port="r"))
P=tank(Aeration(do_setpoint=2.)); print([n for n in P.parameter_names() if "aeration" in n or n.startswith("tank.")])
for x in (-3.,0.,12.): t(f"loop setpoint {x} solved",lambda:(lambda s:float(P.stream(s,"effluent").C_named("SO")[-1]))(P.solve((0.,.2),params=P.parameter_values({"tank_aeration.setpoint":x}))))
P=tank(Aeration(kla=100.)); q=P.default_parameters(); i=P.parameter_index("tank.kla")
t("vector -1e-17 (round-off)",lambda:so(P,params=q.at[i].set(-1e-17))); t("vector 0",lambda:so(P,params=q.at[i].set(0.))); t("vector float32",lambda:so(P,params=jnp.asarray(np.asarray(q,dtype=np.float32)))); t("vector numpy",lambda:so(P,params=np.asarray(q))); t("vector list",lambda:so(P,params=[float(x) for x in q])); t("vector nan",lambda:so(P,params=q.at[i].set(jnp.nan)))
t("vector alpha 1+1e-12",lambda:so(P,params=q.at[P.parameter_index("tank.alpha")].set(1+1e-12)))
t("vmap over kla incl. -5",lambda:np.round(np.asarray(jax.vmap(lambda x:P.solve((0.,.05),params=q.at[i].set(x)).state[-1,7])(jnp.array([-5.,0.,100.]))),4))
P2=cl(1.); C="clar.capture_efficiency"; q2=P2.default_parameters(); j=P2.parameter_index(C)
t("capture 1+1e-12 by name",lambda:P2.solve((0.,1.),params=P2.parameter_values({C:1+1e-12})).state[-1].sum()); t("capture 1+1e-12 vector",lambda:P2.solve((0.,1.),params=q2.at[j].set(1+1e-12)).state[-1].sum())
t("grad at capture 1",lambda:float(jax.grad(lambda x:P2.solve((0.,1.),params=q2.at[j].set(x)).state[-1].sum())(1.)))
t("fd at the limit 1+1e-6",lambda:P2.solve((0.,1.),params=q2.at[j].set(1+1e-6)).state[-1].sum())
print("signatures",inspect.signature(compare_scenarios)); 
for v in (.9,1.25): t(f"compare_scenarios capture {v}",lambda:type(compare_scenarios(P2,{"a":{C:v}},t_span=(0.,1.)) if "t_span" in inspect.signature(compare_scenarios).parameters else compare_scenarios(P2,{"a":{C:v}},(0.,1.))).__name__)
t("steady_state vector 1.25",lambda:P2.steady_state(q2.at[j].set(1.25)).converged); t("run_to_steady_state vector 1.25",lambda:P2.run_to_steady_state(q2.at[j].set(1.25)).converged)
t("solve_sensitivity vector 1.25",lambda:len(P2.solve_sensitivity(q2.at[j].set(1.25),[C],t_span=(0.,1.)))); t("solve_sensitivity at 1",lambda:len(P2.solve_sensitivity(q2,[C],t_span=(0.,1.))))
def eff(vol): 
    P=cl(.9); s=P.solve((0.,1.),t_eval=jnp.linspace(0,1,5)); P.units["clar"].capture_efficiency=vol; return P,s
for n,f in (("mass_balance after an edit to 1.25",lambda:(lambda P,s:P.mass_balance(s))(*eff(1.25))),("stream after an edit",lambda:(lambda P,s:P.stream(s,"clar.overflow").C.shape)(*eff(1.25))),("to_spec after an edit",lambda:len(eff(1.25)[0].to_spec())),("check after an edit",lambda:eff(1.25)[0].check()),("jnp array assigned",lambda:eff(jnp.asarray(.8))[0].solve((0.,1.)).state.shape)): t(n,lambda:str(f())[:90])
sp0=cl(.9).to_spec(); t("spec with capture 1.25",lambda:Plant.from_spec(yaml.safe_load(yaml.safe_dump(sp0)) | {"units":{k:(v|{"capture_efficiency":1.25} if k=="clar" else v) for k,v in sp0["units"].items()}}) if isinstance(sp0,dict) else Plant.from_spec(sp0.replace("0.9","1.25")))
# a profile and a sampler near a limit
te2=jnp.linspace(1.,20.,8)
for truth in (.97,1.):
    P=cl(.8); y0=P.initial_state()*0+.7; s=P.solve((0.,20.),t_eval=te2,params=P.default_parameters().at[P.parameter_index(C)].set(truth),y0=y0); obs=np.asarray(P.stream(s,"clar.overflow").C_named("B"))[:,None]+.02*np.random.default_rng(1).normal(size=(8,1))
    k=dict(target="clar.overflow",observed_channels=["B"],t_span=(0.,20.),y0=y0)
    def fl(**o):
        r=P.calibrate(jnp.asarray(obs),te2,[C],loss="nll",sigma=.02,laplace=True,optimizer=OptimizerConfig(**o),**k); sd=getattr(r,"std",None); return r,float(r.params[P.parameter_index(C)]),r.converged,getattr(r,"at_bound",None)
    t(f"noisy fit, truth {truth}",lambda:fl()[1:]); t(f"noisy fit open, truth {truth}",lambda:fl(use_model_bounds=False)[1:])
    t(f"sampler, truth {truth}",lambda:(lambda z:(np.asarray(z).min(),np.asarray(z).max()))(P.sample_posterior(fl()[0],config=SamplerConfig()).samples))
    from aquakin.plant import plant_profile_likelihood
    t(f"profile grid .9..1.05, truth {truth}",lambda:np.round(np.asarray(plant_profile_likelihood(P,jnp.asarray(obs),te2,[C],grid=np.linspace(.9,1.05,4),profile_param=C,loss="nll",sigma=.02,**k).profile_loss),2))
# 0.6.0
R=os.path.dirname(os.path.dirname(aquakin.__file__)); d=tempfile.mkdtemp(dir="."); shutil.copytree(R+"/tests/fixtures/studies_0_6_0",d+"/p"); shutil.copytree(R+"/tests/fixtures/bsm2_project_0_6_0",d+"/b2")
def st(n,ed=lambda s:s):
    p=f"{d}/p/studies/{n}/study.yaml"; x=yaml.safe_load(open(p)); x=ed(x); yaml.safe_dump(x,open(p,"w")); run_study(p,replace=True); return "ran"
for n in sorted(os.listdir(d+"/p/studies")): t("0.6.0 study "+n,lambda:st(n))
def ed(v): 
    def f(x): x["study"]["scenarios"]={"a":{"tank.T":v}}; return x
    return f
def fs(): P=Plant.from_spec(d+"/b2/flowsheet.yaml") if os.path.isfile(d+"/b2/flowsheet.yaml") else None; P.check(); return P,so(P)[:12]
t("0.6.0 BSM2 project",lambda:fs()[1])
for n in ("bsm1","bsm2"): t("shipped project "+n,lambda:(lambda P:(str(P.check())[:40].replace("\n"," "),float(np.asarray(P.solve((0.,.05)).state)[-1].sum())))(Plant.from_spec(R+f"/aquakin/projects/{n}/flowsheet.yaml")))
shutil.rmtree(d)
