import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp
from aquakin.plant import *
print(aquakin.__file__); m=aquakin.load_model("asm1")
for f,Q in ((.5,1000.),(.02,1000.),(.005,1000.),(.005,0.),(.02,300.)):
    p=Plant("p",time_unit="d"); p.add_unit(SBRUnit("r",m,[SBRPhase("fill",.05,feed=True),SBRPhase("react",.1,kla=240.),SBRPhase("settle",.05,settle=True),SBRPhase("decant",.05,decant=True)],full_volume=1000.,feed_flow=6000.,decant_flow=4000.,settling=InterfaceSettling(v_settle=200.,area=200.),initial_fraction=.5,conditions={"T":293.15},feed="storage",storage_volume=600.,storage_initial_fraction=f))
    p.add_influent("f",InfluentSeries.constant(m,Q=Q,SS=60.,XS=100.,XI=50.,SNH=25.,SALK=7.),to="r.feed"); t=np.linspace(0,.5,2001)
    try: s=p.solve((0,.5),t_eval=jnp.asarray(t),rtol=1e-7); y=np.asarray(s.unit_state("r")); I=lambda x:np.trapezoid(np.asarray(s.stream("r."+x).Q),t); print(__import__("hashlib").md5(np.asarray(s.state).tobytes()).hexdigest(),f"storage start {f} Q {Q}: V {y[-1,m.n_species]:.4f} storage min {y[:,-1].min():.4f} end {y[-1,-1]:.4f} effl {I('effluent'):.3f} over {I('overflow'):.3f} water {Q*.5-I('effluent')-I('overflow')-(y[-1,m.n_species]+y[-1,-1]-y[0,m.n_species]-y[0,-1]):.1e} XI {y[-1,2]:.6f}")
    except Exception as e: print(f,Q,type(e).__name__,str(e)[:200])
