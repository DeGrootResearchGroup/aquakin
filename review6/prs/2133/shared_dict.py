import warnings,numpy as np,jax.numpy as jnp,aquakin; warnings.simplefilter('ignore')
from aquakin.plant import *
print(aquakin.__file__); a=aquakin.load_model('asm1'); F={"SS":60.,"XS":100.,"XB_H":300.,"XB_A":30.,"SNO":5.,"SNH":30.,"SALK":7.}; ts=jnp.array([0.,.2,.4])
def tank(r=1000.,c=None): return ActivatedSludgeTank('basin',a,zones=[TankZone('anox',500.),TankZone('aer',800.,aerated=True)],conditions={'T':293.15} if c is None else c,aeration=Aeration(kla=120.),internal_recycle=r)
def plant(tk): p=Plant('w',time_unit='d'); p.add_unit(tk); p.add_influent('feed',a.influent(F,Q=2000.),to='basin.in'); return p
def t(n,f):
    try: print(n,f(),flush=True)
    except Exception as e: print(n,type(e).__name__,str(e)[:260],flush=True)
sn=lambda p:round(float(p.stream(p.solve((0.,.4),t_eval=ts),'basin.out').C_named('SNH')[-1]),5)
tk=tank(); p=plant(tk); s=p.solve((0.,.4),t_eval=ts); t('1 before: aeration energy',lambda:evaluate_plant(p,s).energy['aeration']); tk.internal_recycle=5000.
t('1 after editing the tank',lambda:evaluate_plant(p,s).energy['aeration'])
c={'T':293.15}; p1=plant(tank(c=c)); c['T']=283.15; p2=plant(tank(c=c)); t('2 plant 1 (293 K)',lambda:sn(p1)); t('2 plant 2 (283 K)',lambda:sn(p2)); t('2 RIGHT',lambda:(sn(plant(tank())),sn(plant(tank(c={'T':283.15})))))
