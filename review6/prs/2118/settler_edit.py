"""Alone. A layered settler with its re-mixing rate given, its velocity left at the default; solved, then
v_settle changed on the settler object the user passed in; solved again. RIGHT: the same as a plant built with 200."""
import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp
from aquakin.plant import Plant, SBRUnit, SBRPhase, LayeredSettling, InfluentSeries
print(aquakin.__file__)
m=aquakin.load_model("asm1"); H=1/24
def plant(s,clock="d"):
    k={"d":1.,"h":24.}[clock]; h=k/24
    p=Plant("p",time_unit=clock)
    ph=[SBRPhase("fill",h,feed=True),SBRPhase("settle",.5*h,settle=True),SBRPhase("decant",h,decant=True)]
    p.add_unit(SBRUnit("sbr",m,phases=ph,full_volume=1000.,feed_flow=7200./k,decant_flow=7200./k,feed="storage",storage_volume=1500.,settling=s,conditions={"T":288.15}))
    p.add_influent("f",InfluentSeries.constant(m,Q=3600.,SS=70.,XI=1000.,SNH=30.,SALK=7.),to="sbr.feed"); return p
def xi(p,h=H):
    sol=p.solve((0,2.5*h),t_eval=jnp.linspace(1.6*h,2.4*h,9),rtol=1e-7,atol=1e-7); return float(np.asarray(sol.stream("sbr.effluent").C_named("XI")).mean())
if __name__=="__main__":
    s=LayeredSettling(area=250.,remix_rate=1000.); p=plant(s); a=xi(p); s.v_settle=200.; got=xi(p)
    print("before edit",a,"\nGOT after edit",got,"\nRIGHT (built with 200)",xi(plant(LayeredSettling(area=250.,remix_rate=1000.,v_settle=200.))))
    print("default on d and h clocks", xi(plant(LayeredSettling(area=250.))), xi(plant(LayeredSettling(area=250.),"h"),1.))
