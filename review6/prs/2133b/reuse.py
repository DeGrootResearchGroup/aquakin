"""One tank object reused for a sweep: build every plant first, then solve each. And: read an old solution after editing the tank."""
import warnings,numpy as np,jax.numpy as jnp,aquakin,tempfile
from aquakin.plant import *
from aquakin.plant import performance
warnings.simplefilter('ignore'); print(aquakin.__file__); a=aquakin.load_model('asm1')
F={"SS": 60.0, "XS": 100.0, "XB_H": 300.0, "XB_A": 30.0, "SNO": 5.0, "SNH": 30.0,"SALK": 7.0}; ts=jnp.array([0.,.2,.4])
def tank(r): return ActivatedSludgeTank('basin',a,zones=[TankZone('anox',500.),TankZone('aer',800.,aerated=True)],conditions={'T':293.15},aeration=Aeration(kla=120.),internal_recycle=r)
def plant(tk): p=Plant('w',time_unit='d'); p.add_unit(tk); p.add_influent('feed',a.influent(F,Q=2000.),to='basin.in'); return p
no=lambda p:round(float(p.stream(p.solve((0.,.4),t_eval=ts),'basin.out').C_named('SNO')[-1]),6)
def t(n,f):
    try: print(f'{n:52}',f(),flush=True)
    except Exception as e: print(f'{n:52}',type(e).__name__,str(e)[:330],flush=True)
right=[no(plant(tank(r))) for r in (1000.,4000.,9000.)]; print('RIGHT, a tank of its own per plant',right)
tk=tank(1000.); ps=[]
for r in (1000.,4000.,9000.): tk.internal_recycle=r; ps.append(plant(tk))
for r,p in zip((1000.,4000.,9000.),ps): t(f'shared tank object, plant built at recycle {r}',lambda:no(p))
tk=tank(1000.); out=[]
for r in (1000.,4000.,9000.): tk.internal_recycle=r; p=plant(tk); out.append(no(p))
print('shared tank, solved inside the loop',out)
tk=tank(1000.); p=plant(tk); s=p.solve((0.,.4),t_eval=ts); st=p.stream(s,'basin.out').C_named('SNO')[-1]; tk.internal_recycle=9000.
t('old solution: stream',lambda:float(p.stream(s,'basin.out').C_named('SNO')[-1])==float(st)); t('old solution: evaluate_plant',lambda:round(evaluate_plant(p,s).effluent['NOx']['mean'],4) if 1 else 0)
t('old solution: list/check',lambda:len(p.check())); t('solve again (recycle still 1000 inside)',lambda:no(p)); t('save',lambda:len(p.to_spec())); t('steady_state',lambda:p.steady_state().converged)
tk.internal_recycle=1000.; t('undone, solve',lambda:no(p))
