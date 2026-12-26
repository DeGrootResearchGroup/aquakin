"""How quiet must the SBR be before forward sensitivities skip phases? Scan cycle length and decay rate: worst volume error of
solve_sensitivity's own trajectory at the default tolerance (RIGHT 50 at each cycle end), and forward vs reverse Fisher std."""
import sys; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/derivs")
from harness import *; warnings.simplefilter("ignore")
from aquakin.plant import *
from aquakin.plant import SBRPhase
m=aquakin.load_model_from_file('/home/user/aquakin/tests/fixtures/sbr_decay_model.yaml'); K="sbr_decay.A_to_B.k"
for R in (240.,1388.):
    P=R+52; pl=Plant("s",time_unit="s")
    ph=[SBRPhase("fill",5.,feed=True),SBRPhase("react",R,mixed=True),SBRPhase("settle",40.,settle=True),SBRPhase("decant",5.,decant=True),SBRPhase("idle",2.)]
    pl.add_unit(SBRUnit("sbr",m,ph,full_volume=100.,feed_flow=8.,decant_flow=8.,settling=InterfaceSettling(v_settle=2.,area=10.,remix_rate=1.),particulate_species=["B"],initial_fraction=.5,conditions={"T":293.15},feed="storage",storage_volume=100.))
    pl.add_influent("f",m.influent({"A":1.},Q=40./P),to="sbr.feed"); n=[K,"sbr.decant_flow"]
    for N in (3,8):
        te=jnp.asarray([P*i for i in range(1,N+1)]); td=te-4.5
        for k in (1e-3,.01,.03,.1):
            q=pl.parameter_values({K:k}); _,ys,S=pl.solve_sensitivity(q,n,t_span=(0.,N*P),t_eval=te); V=np.asarray(ys[:,m.n_species])
            F=[]
            for md in("forward","reverse"):
                try: F.append(list(plant_fisher_information(pl,[("sbr.effluent",["A"])],td,n,sigma=.01,mode=md,params=q,t_span=(0.,N*P)).std().values()))
                except Exception as e: F.append(type(e).__name__)
            print("react",R,"cycles",N,"k",k,"V",np.round(V,1),"S_V/dQ",np.round(np.asarray(S[:,m.n_species,1]),1),"Fisher std fwd",F[0],"rev",F[1],flush=True)
