from harness import *
warnings.simplefilter("ignore")
from tests import conftest as CF
from aquakin.plant import SBRPhase, PlantSensitivitySettings as PS, SBRUnit, InterfaceSettling, Plant
sbrm=aquakin.load_model_from_file('/home/user/aquakin/tests/fixtures/sbr_decay_model.yaml')
make=CF.make_small_sbr_plant.__wrapped__(sbrm) if hasattr(CF.make_small_sbr_plant,'__wrapped__') else CF.make_small_sbr_plant.__pytest_wrapped__.obj(sbrm)
for R in (500.,2000.,5000.):
    P=R+52
    ph=[SBRPhase("fill",5.,feed=True),SBRPhase("react",R,mixed=True),SBRPhase("settle",40.,settle=True),SBRPhase("decant",5.,decant=True),SBRPhase("idle",2.)]
    pl=make("storage",initial_fraction=0.45,phases=ph,Q=50/P)
    te=jnp.asarray([P*1,2*P,3*P])
    n=['sbr.feed_flow', 'sbr.decant_flow']
    s=pl.solve((0.,3*P),t_eval=te)
    ts,ys,S,st=pl.solve_sensitivity(None,n,t_span=(0.,3*P),t_eval=te,return_stats=True)
    print(R,"V solve",np.round(s.state[:,2],3),"V sens",np.round(ys[:,2],3), "dV/dfeed,dec",np.round(S[-1,2],3), int(st.accepted))
