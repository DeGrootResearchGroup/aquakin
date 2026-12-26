"""Alone: an aerated tank (kLa 120) followed by a tank whose aeration strips another gas: Aeration(species=..., do_sat=0).
RIGHT oxygen: tank a's 120*(8-SO)*500/1000 only."""
import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp, tempfile
from aquakin.plant import *
print(aquakin.__file__); C={"T":293.15}; a1=aquakin.load_model("asm1"); d=tempfile.mkdtemp()
def run(tag,m,sp,**feed):
    p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit("a",m,500.,["in"],aeration=Aeration(kla=120.),conditions=C)); p.add_unit(CSTRUnit("strip",m,500.,["in"],aeration=Aeration(kla=100.,species=sp,do_sat=0.),conditions=C))
    p.add_influent("f",InfluentSeries.constant(m,Q=1000.,**{**dict(SS=50.,SNH=20.,SALK=7.),**feed}),to="a.in"); p.connect("a","strip"); t=np.linspace(0,1,41); s=p.solve((0,1.),t_eval=jnp.asarray(t)); ev=p.evaluate(s)
    print(tag,"GOT",ev.oxygen,"RIGHT",round(np.trapezoid(60*(8-np.asarray(s.C_named("a","SO"))),t),3),[n for n in ev.notes if "oxygen t" in n])
run("ammonia stripped",a1,"SNH")
for u in ("g/m3","mol/m3","gCH4/m3"):
    f=f"{d}/{len(u)}.yaml"; open(f,"w").write(f'model: {{name: g, extends: asm1}}\nspecies:\n  - {{name: SG, units: "{u}", default_concentration: 0.0, phase: soluble, description: a gas, composition: {{}}}}\n')
    try: run("gas in "+u,aquakin.load_model_from_file(f),"SG",SG=20.)
    except Exception as e: print(u,type(e).__name__,str(e)[:300])
