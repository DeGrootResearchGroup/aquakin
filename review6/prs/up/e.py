exec(open("up/a.py").read().split("def tkn")[0]); import inspect,os
exec(open("up/c.py").read().split("tr(\"aquakin.fit\"")[0].split("def tr")[0].split("import aquakin")[0]) if False else None
exec("\n".join(l for l in open("up/c.py").read().splitlines()[2:6]))
from aquakin.plant import PlantSensitivitySettings
P2={pn:.8}
tr("BatchReactor(rtol=)",lambda:aquakin.BatchReactor(m,m.default_conditions(),rtol=1e-8)); tr("SolverSettings all",lambda:aquakin.SolverSettings(rtol=1e-6,atol=1e-9,integrator=aquakin.IntegratorConfig(),diff=aquakin.DifferentiationConfig()) and "ok")
tr("priors=dict",lambda:fc(priors={pn:(1.,.2)})); tr("priors=PriorConfig(extra)",lambda:fc(priors=aquakin.PriorConfig(extra={pn:(1.,.2)})).params_named)
for v in (False,True): tr(f"use_priors={v}",lambda:fc(use_priors=v))
sw=lambda f:sorted(inspect.signature(f).parameters)
tr("SweepConfig",lambda:sw(aquakin.SweepConfig)); tr("profile_likelihood",lambda:sw(aquakin.profile_likelihood)); tr("SensitivityConfig",lambda:sw(aquakin.SensitivityConfig)); tr("reactor.solve_sensitivity",lambda:sw(R.solve_sensitivity)); tr("Plant.solve_sensitivity",lambda:sw(Plant.solve_sensitivity)); tr("PlantSensitivitySettings",lambda:sw(PlantSensitivitySettings)); tr("AxialGeometry",lambda:str(inspect.signature(aquakin.AxialGeometry))[:120]); tr("LaplaceConfig",lambda:sw(aquakin.LaplaceConfig)); tr("identifiability",lambda:sw(aquakin.identifiability)); tr("Plant.solve",lambda:[k for k in ("rtol","atol","integrator","diff") if k in sw(Plant.solve)])
tr("pKa",lambda:[p for p in aquakin.load_model("ozone_bromate").parameters if "pKa" in p])
tr("LaplaceConfig(eig_keep)",lambda:aquakin.LaplaceConfig(eig_keep=1)); tr("SBRUnit no feed",lambda:SBRUnit("r",a1,[SBRPhase("a",.1)],full_volume=1.,feed_flow=1.,decant_flow=1.,settling=InterfaceSettling(v_settle=1.,area=1.))); tr("Plant()",lambda:Plant("x").name); tr("wats_ext",lambda:aquakin.load_model("wats_sewer_extended"))
tr("esdirk",lambda:[("newton_iters" in sw(getattr(__import__("aquakin.integrate",fromlist=["x"]),n))) for n in ("esdirk_adjoint_solve","esdirk_adjoint_trajectory") if hasattr(__import__("aquakin.integrate",fromlist=["x"]),n)]); tr("n2o params",lambda:[p for p in aquakin.load_model("asm3_2step_n2o").parameters if "eta_AOB" in p or "q_AOB_N2O" in p]); tr("criterion",lambda:sw(Plant.run_to_steady_state)); print(os.path.exists("../../pr/up/examples/pna_intermittent_aeration.py"))
tr("sample_posterior prior_space",lambda:"prior_space" in sw(aquakin.sample_posterior)); tr("predictive_band",lambda:sw(aquakin.CalibrationResult.predictive_band)); from aquakin.plant import build_a2o; tr("a2o wastage",lambda:inspect.signature(build_a2o).parameters.get("wastage_flow"))
