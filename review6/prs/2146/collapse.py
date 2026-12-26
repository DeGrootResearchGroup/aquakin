"""Alone: an SBR whose holding tank (12 m3) is drawn to its lower limit each fill (feed 60, draw 150 m3/d), at tight tolerances. RIGHT: solves, as on main7, and the clocks agree."""
import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp, time
from aquakin.plant import *
print(aquakin.__file__); m=aquakin.load_model_from_file("/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/simple_model.yaml")
def sbr(clock,rt,Q=60.,days=1.2):
    k={"d":1.,"h":24.,"s":86400.}[clock]; p=Plant("p",time_unit=clock)
    ph=[SBRPhase("fill",.1*k,feed=True),SBRPhase("react",.2*k),SBRPhase("settle",.05*k,settle=True),SBRPhase("decant",.05*k,decant=True)]
    p.add_unit(SBRUnit("sbr",m,ph,full_volume=30.,feed_flow=150./k,decant_flow=300./k,settling=InterfaceSettling(40./k,area=10.,remix_rate=600./k),particulate_species=["B"],conditions={"T":293.15},feed="storage",storage_volume=12.))
    p.add_influent("f",InfluentSeries(t=jnp.array([0.,1e6]),Q=jnp.array([Q,Q])/86400.,C=jnp.array([[1.,2.]]*2),model=m),to="sbr.feed")
    s=p.solve((0,days*k),t_eval=jnp.asarray(np.linspace(0,days*k,25)),rtol=rt,params=p.default_parameters().at[0].set(1e-5)); return np.asarray(s.unit_state("sbr"))
def tank(clock,rt,Q=10.):
    k={"d":1.,"h":24.}[clock]; p=Plant("p",time_unit=clock); p.add_unit(StorageTank("st",m,volume=50.,output_flow=40./k)); p.add_influent("f",InfluentSeries(t=jnp.array([0.,1e6]),Q=jnp.array([Q,Q])/86400.,C=jnp.array([[1.,2.]]*2),model=m),to="st.in"); s=p.solve((0,3.*k),t_eval=jnp.asarray(np.linspace(0,3.*k,25)),rtol=rt,params=p.default_parameters().at[0].set(1e-5)); return np.asarray(s.unit_state("st"))
for nm,f in (("SBR",sbr),("StorageTank",tank)):
    for rt in (1e-6,1e-8,1e-10):
        for c in "dh":
            t0=time.time()
            try: y=f(c,rt); print(f"{nm} rtol {rt:g} clock {c}: ok, end {y[-1].round(6)} [{time.time()-t0:.0f}s]",flush=True)
            except Exception as e: print(f"{nm} rtol {rt:g} clock {c}: {type(e).__name__} {str(e)[:150]} [{time.time()-t0:.0f}s]",flush=True)
