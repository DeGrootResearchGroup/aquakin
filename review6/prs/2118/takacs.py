import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp
from aquakin.plant import Plant, TakacsClarifier, InfluentSeries
print(aquakin.__file__); m=aquakin.load_model("asm1")
D=dict(v0=474.,vmax=250.,rh=5.76e-4,rp=2.86e-3,fns=2.28e-3,X_threshold=3000.)
def P(clock,**kw):
    k={"d":1,"h":24}[clock]; p=Plant("p",time_unit=clock)
    p.add_unit(TakacsClarifier("st",m,area=1500.,height=4.,underflow_Q=18000./k,**kw)); p.add_influent("f",InfluentSeries.constant(m,Q=36000.,XB_H=2500.,XI=1500.,SNH=1.),to="st"); return p,k
def r(pk): 
    p,k=pk; s=p.solve((0,1.*k),t_eval=jnp.array([0.,1.*k]),rtol=1e-8,atol=1e-8); return ["%.6f"%float(np.asarray(s.stream(x).C_named("XB_H"))[-1]) for x in ("st.overflow","st.underflow")]
own=lambda k:{**D,"v0":300./k,"vmax":150./k}
print("d default",r(P("d")),"d own",r(P("d",settling_params=own(1))))
print("h default",r(P("h")),"h own built",r(P("h",settling_params=own(24))))
x=P("h"); u=x[0].units["st"]; r(x); u.settling_params=own(24); print("h own set after solve",r(x))
u.settling_params=dict(D); print("h back to defaults",r(x))
u.settling_params["v0"]=300/24; u.settling_params["vmax"]=150/24; print("h dict edited in place",r(x))
