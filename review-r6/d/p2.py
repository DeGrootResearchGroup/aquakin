import aquakin,inspect,re,warnings
import numpy as np, jax.numpy as jnp, traceback
def T(name,f):
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always'); r=f()
        print(f'## {name}: {r}', [str(x.category.__name__)+': '+str(x.message)[:200] for x in w] or '')
    except Exception as e: print(f'## {name}: EXC {type(e).__name__}: {str(e)[:350]}')
S=lambda f: T(getattr(f,'__name__',str(f)), lambda: inspect.signature(f))
import aquakin.plant as P
from aquakin.plant import bsm
for f in [aquakin.calibrate,aquakin.Plant.calibrate,aquakin.IntegratorConfig,aquakin.SolverSettings,aquakin.OptimizerConfig,aquakin.LaplaceConfig,aquakin.FreeICConfig,aquakin.PriorConfig,aquakin.SamplerConfig,aquakin.SweepConfig,aquakin.BootstrapConfig,aquakin.DifferentiationConfig,aquakin.identifiability,aquakin.AxialGeometry,aquakin.Aeration,aquakin.AerationSystem,aquakin.Limit,aquakin.EvaluationSettings,aquakin.CostFactors,aquakin.design_from_candidates,aquakin.optimize_experiment,aquakin.fisher_information_from_fn,aquakin.sobol_indices,aquakin.dgsm,aquakin.carbon_footprint,aquakin.Plant,aquakin.Plant.solve,aquakin.Plant.steady_state,aquakin.Plant.run_to_steady_state,aquakin.sample_posterior,aquakin.profile_likelihood,P.TakacsClarifier,P.PIController,P.InterfaceSettling,P.SBRUnit,P.IFASUnit,P.IdealClarifier,P.IdealThickener,P.Sensor,P.UVUnit,P.ChlorineContactUnit,bsm.build_bsm1,bsm.build_bsm1_closed_loop,bsm.bsm1_do_aeration,bsm.build_bsm2,P.build_a2o,P.ADM1DigesterUnit,P.HeadspaceDigesterUnit,P.PrimaryClarifier,aquakin.IdentifiabilityResult.largest_identifiable_subset,aquakin.IdentifiabilityResult.identifiable_subsets,P.PlantSensitivitySettings,aquakin.SensitivityConfig,aquakin.InfluentFractions,P.FerricDose]: S(f)
import glob,os
for n in sorted(os.path.basename(p)[:-5] for p in glob.glob('/home/user/aquakin/aquakin/models/*.yaml')):
    m=aquakin.load_model(n)
    pri=[a for a in dir(m) if 'prior' in a.lower()]
    pr=getattr(m,'parameter_priors',None) or getattr(m,'priors',None) or getattr(m,'param_priors',None)
    print(n,'clip',m.clip_negative_states,'priors',len(pr) if pr is not None else pri,'phases',set(getattr(m,'species_phase',{}).values()) if hasattr(m,'species_phase') else [a for a in dir(m) if 'phase' in a], 'pops',[(p.name) for p in m.populations], [p.store_limits for p in m.populations if p.store_limits],'unitsfind',len(m.check_units()),'gases',m.gases)
T('T extra ozone',lambda: aquakin.BatchReactor(aquakin.load_model('ozone_bromate'),aquakin.OperatingConditions(pH=7,OH_scavenging=5e4,T=293.)))
T('names',lambda:[a for a in ['fit','calibrate'] if hasattr(aquakin,a)])
# templates
import aquakin.study as st
T('templates',lambda: st.project_templates())
import aquakin.integrate as I; T('collapse',lambda: issubclass(I.StepCollapseError,I.StepBudgetError))
