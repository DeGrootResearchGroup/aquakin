"""The docs' SBR (custom_flowsheets.md, 0.65 d cycle) at defaults: solve_sensitivity's own states vs solve, forward S vs FD, over 6
cycles, saves at cycle ends; plus the quiet daily SBR with a tracer: Fisher and sensor ranking forward (default) vs reverse vs FD."""
import sys,os; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/derivs")
from harness import *; warnings.simplefilter("ignore")
from aquakin.plant import *
from aquakin.plant import SBRPhase
import aquakin.plant.sensitivity as SM, aquakin.integrate._solver as SO
def fix(T):
    if os.environ.get("FIX"):
        global o; o=globals().get("o",SM.sampled_rhs)
        def pat(plant,rhs,th): return SO.with_sample_times(o(plant,rhs,th),jnp.asarray(sorted({float(x) for u in plant.units.values() if hasattr(u,"cycle_events") for e in u.cycle_events(0.,T) for x in e.at_times})))
        SM.sampled_rhs=pat
if "docs" in sys.argv:
    m=aquakin.load_model("asm1"); P=.65; T=6*P; fix(T)
    ph=[SBRPhase("fill",.1,feed=True),SBRPhase("react",.3,kla=240.),SBRPhase("settle",.1,settle=True),SBRPhase("decant",.1,decant=True),SBRPhase("idle",.05)]
    pl=Plant("s",time_unit="d"); pl.add_unit(SBRUnit("sbr",m,ph,full_volume=1000.,feed_flow=5000.,decant_flow=5000.,settling=InterfaceSettling(v_settle=400.,area=200.),particulate_species=["XI","XS","XB_H","XB_A","XP","XND"],initial_fraction=.5,conditions={"T":293.15},feed="storage",storage_volume=600.))
    pl.add_influent("feed",m.influent({"SI":30.,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.},Q=769.),to="sbr.feed")
    te=jnp.asarray([P*k for k in range(1,7)]); n=["asm1.muH","sbr.decant_flow","sbr.react.kla"]; ix=[m.species_index[s] for s in("SNH","SO","XB_H")]+[m.n_species]
    a=pl.solve((0.,T),t_eval=te); ts,ys,S,st=pl.solve_sensitivity(None,n,t_span=(0.,T),t_eval=te,return_stats=True)
    print("solve ",np.round(np.asarray(a.state[-1,jnp.asarray(ix)]),3),"\nsens y",np.round(np.asarray(ys[-1,jnp.asarray(ix)]),3),"V all",np.round(np.asarray(ys[:,m.n_species]),2),int(st.accepted))
    q=pl.default_parameters()
    for j,k in enumerate(n):
        i=pl.parameter_index(k); d=1e-3*float(q[i]); u,v=[pl.solve((0.,T),t_eval=te,params=q.at[i].add(z),rtol=1e-8).state[-1] for z in(d,-d)]
        fd=np.asarray(u-v)/2/d; print(k,"FD",fd[ix],"S",np.asarray(S[-1,jnp.asarray(ix),j]),flush=True)
else:
    P=1440.; T=3*P; fix(T); m=aquakin.load_model_from_file('/home/user/aquakin/tests/fixtures/sbr_decay_model.yaml')
    ph=[SBRPhase("fill",5.,feed=True),SBRPhase("react",1388.,mixed=True),SBRPhase("settle",40.,settle=True),SBRPhase("decant",5.,decant=True),SBRPhase("idle",2.)]
    pl=Plant("s",time_unit="s"); pl.add_unit(SBRUnit("sbr",m,ph,full_volume=100.,feed_flow=8.,decant_flow=8.,settling=InterfaceSettling(v_settle=2.,area=10.,remix_rate=1.),particulate_species=["B"],initial_fraction=.5,conditions={"T":293.15},feed="storage",storage_volume=100.))
    pl.add_influent("f",m.influent({"A":1.},Q=40./P),to="sbr.feed")
    K="sbr_decay.A_to_B.k"; q=pl.parameter_values({K:3e-4}); n=[K,"sbr.decant_flow"]; te=jnp.asarray([1000.,1430.,2400.,2875.,3800.,4315.]); C=[("sbr.effluent",["A"])]
    h=lambda p:np.asarray(pl.stream(pl.solve((0.,T),t_eval=te,params=p,rtol=1e-9),"sbr.effluent").C[:,m.species_index["A"]])
    J=np.stack([(h(q.at[pl.parameter_index(k)].add(d))-h(q.at[pl.parameter_index(k)].add(-d)))/2/d for k,d in zip(n,(3e-7,1e-2))],1)/.01
    print("RIGHT (FD) std",dict(zip(n,np.sqrt(np.diag(np.linalg.inv(J.T@J))))))
    for md in("forward","reverse"): print("Fisher",md,plant_fisher_information(pl,C,te,n,sigma=.01,mode=md,params=q,t_span=(0.,T)).std(),flush=True)
