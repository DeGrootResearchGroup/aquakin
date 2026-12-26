from harness import *
warnings.simplefilter("ignore")
from tests import conftest as CF
from aquakin.plant import SBRPhase
sbrm=aquakin.load_model_from_file('/home/user/aquakin/tests/fixtures/sbr_decay_model.yaml')
make=CF.make_small_sbr_plant.__wrapped__(sbrm) if hasattr(CF.make_small_sbr_plant,'__wrapped__') else CF.make_small_sbr_plant.__pytest_wrapped__.obj(sbrm)
ph=[SBRPhase("fill",5.,feed=True),SBRPhase("react",150.,mixed=True),SBRPhase("settle",40.,settle=True),SBRPhase("decant",5.,decant=True),SBRPhase("idle",2.)]
pl=make("storage",initial_fraction=0.45,phases=ph,Q=50/202.)
te=jnp.linspace(0,808.,9)[1:]
n=['sbr_decay.A_to_B.k', 'sbr.feed_flow', 'sbr.decant_flow']
for te in (jnp.linspace(0,808.,9)[1:], jnp.asarray([808.])):
  for rt in(1e-6,1e-4,1e-3,1e-9):
    s=pl.solve((0.,808.),t_eval=te,rtol=rt)
    from aquakin.plant import PlantSensitivitySettings as PS
    ts,ys,S,st=pl.solve_sensitivity(None,n,t_span=(0.,808.),t_eval=te,settings=PS(rtol=rt),return_stats=True)
    print(rt,"V solve",np.round(s.state[:,2],3)[-4:],"V sens",np.round(ys[:,2],3)[-4:], "dV/dfeed,dec",np.round(S[-1,2],3), st)
