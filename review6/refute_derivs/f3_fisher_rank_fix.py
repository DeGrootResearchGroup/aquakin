"""SBR (24 h cycle; tracer-like A->B, k=0) forward derivatives at defaults: Fisher, sensor ranking, reverse mode; then the
candidate fix (steps also land on the units' cycle_events). RIGHT: V after n cycles = 50 + n*(40 - 5*Qdec), dV/dQdec=-5n;
Fisher for measuring V at the ends of 3 cycles, sigma 1: 25*(1+4+9)=350 -> std 0.05345. FIX=1 applies the fix."""
import sys,os; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/derivs")
from harness import *; warnings.simplefilter("ignore")
from aquakin.plant import *
from aquakin.plant import SBRPhase
import aquakin.plant.sensitivity as SM, aquakin.integrate._solver as SO
P=1440.; T=3*P; P3=P
if os.environ.get("FIX"):
    o=SM.sampled_rhs
    def pat(plant,rhs,th):
        ts=sorted({float(x) for u in plant.units.values() if hasattr(u,"cycle_events") for e in u.cycle_events(0.,T) for x in e.at_times}); return SO.with_sample_times(o(plant,rhs,th),jnp.asarray(ts))
    SM.sampled_rhs=pat
m=aquakin.load_model_from_file('/home/user/aquakin/tests/fixtures/sbr_decay_model.yaml')
def mk():
    ph=[SBRPhase("fill",5.,feed=True),SBRPhase("react",1388.,mixed=True),SBRPhase("settle",40.,settle=True),SBRPhase("decant",5.,decant=True),SBRPhase("idle",2.)]
    pl=Plant("s",time_unit="s")
    pl.add_unit(SBRUnit("sbr",m,ph,full_volume=100.,feed_flow=8.,decant_flow=8.,settling=InterfaceSettling(v_settle=2.,area=10.,remix_rate=1.),particulate_species=["B"],initial_fraction=.5,conditions={"T":293.15},feed="storage",storage_volume=100.))
    pl.add_influent("f",m.influent({"A":1.},Q=40./P),to="sbr.feed"); return pl
pl=mk(); te=jnp.asarray([P,2*P,3*P]); n=["sbr.decant_flow"]; vi=m.n_species; f=lambda s:s.state[:,vi]
fd=(np.asarray(f(pl.solve((0.,T),t_eval=te,params=pl.parameter_values({n[0]:8.01}))))-np.asarray(f(pl.solve((0.,T),t_eval=te,params=pl.parameter_values({n[0]:7.99})))))/.02
print("FD",fd)
for md in ("forward","reverse"):
    try: print("dV/dQdec",md,np.asarray(pl.dynamic_sensitivity(output_fn=f,t_span=(0.,T),t_eval=te,wrt=n,mode=md)).ravel(),flush=True)
    except Exception as e: print(md,type(e).__name__,str(e)[:200])
g=lambda y,p:y[...,vi:vi+1]
import inspect; print(inspect.signature(plant_fisher_information)) if os.environ.get("SIG") else None
for md in ("forward","reverse"):
    # state channels: B in tank depends on V; use A and B conc. as observables
    try: print("Fisher std(Qdec) from A,B",md,plant_fisher_information(pl,[("sbr",["A","B"])],te,n,sigma=.01,mode=md,t_span=(0.,T)).std(),flush=True)
    except Exception as e: print(md,type(e).__name__,str(e)[:300])
