import aquakin,numpy as np; print(aquakin.__file__)
from aquakin.plant import CSTRUnit, InfluentSeries, Plant
m=aquakin.load_model("asm1"); p=Plant("z",time_unit="d"); p.add_unit(CSTRUnit("tank",m,1000.,["in"],conditions={"T":288.15})); p.add_influent("feed",InfluentSeries.constant(m,Q=2000.,SS=60.,XB_H=30.,SNH=30.),to="tank.in")
try: s=p.solve((0,1),integrator=aquakin.IntegratorConfig(dtmax=.05)); print("ok",np.asarray(s.state)[-1][:3])
except Exception as e: print("ERR",e)
