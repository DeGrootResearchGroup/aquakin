"""Follow each advice of the refusal for every controller setting; dosing loops; time of a repeated solve; Takacs edited against built; compiled solve against fresh."""
import sys; src=open('refuse.py').read().split("ctl='tank_aeration'")[0]; exec(src); ctl='tank_aeration'
import re
def adv(mkp,name):
    for k,v in (('setpoint',1.),('Kp',5.),('Ti',.5),('Tt',.7),('offset',3.),('out_max',50.),('out_min',5.),('use_antiwindup',False)):
        p=mkp(); b=so(p); c=p.units[name]; setattr(c,k,v)
        try: x=so(p); print(name,k,'solve ran:','IGNORED' if x==b else 'took effect'); continue
        except Exception as e: msg=str(e)
        m=re.search(r"parameter_values\(\{'([^']+)'",msg); q=mkp(); so(q)
        if m is None: print(name,k,"refused; no parameter offered:",msg[-190:]); continue
        try: r=so(q,q.parameter_values({m.group(1):v})); print(name,k,'refused; parameter advice',m.group(1),'works, changes result',r!=b)
        except Exception as e: print(name,k,'refused; parameter advice',m.group(1),'FAILS',type(e).__name__,str(e)[:160])
adv(cs,ctl)
def dose(sp=1.5):
    p=Plant('w',time_unit='d'); p.add_unit(DosingUnit('dose',reagent=a.influent({'SS':4.0e5},Q=0.) if 0 else __import__('aquakin.plant',fromlist=['Reagent']).Reagent(a,{'SS':4.0e5}) if hasattr(__import__('aquakin.plant'),'x') else R0,setpoint=sp,measured_species='SNO',sensor='tank',Kp=-.5,Ti=.1,flow_max=5.)); 
    p.add_unit(CSTRUnit('tank',a,volume=800.,input_port_names=['in'],conditions={'T':293.15})); p.connect('dose.out','tank.in'); p.add_influent('feed',a.influent(F,Q=2000.),to='dose.in'); return p
import aquakin.plant as AP,inspect; print([n for n in dir(AP) if 'eagent' in n or 'osing' in n],inspect.signature(AP.DosingUnit))
try:
    R0=AP.Reagent('carbon',a,{'SS':4.0e5}) if hasattr(AP,'Reagent') else None; p=dose(); print('dosing',so(p),list(p.units)); adv(dose,[n for n in p._derived_units][0])
except Exception as e: print('dosing',type(e).__name__,str(e)[:300])
A=Aeration(do_setpoint=2.)
def g():
    p=gp2(T2(A),'d',1.); x=no2(p,1.); q=gp2(T2(A),'h',24.); y=no2(q,24.); return x,y,no2(p,1.)==x
def T2(A,r=1000.): return ActivatedSludgeTank('basin',a,zones=[TankZone('anox',500.),TankZone('aer',800.,aerated=True)],conditions={'T':293.15},aeration=A,internal_recycle=None)
def gp2(tk,u,c): p=Plant('w',time_unit=u); p.add_unit(tk); p.add_influent('feed',a.influent(F,Q=2000./c),to='basin.in'); return p
no2=lambda p,c:round(float(p.stream(p.solve((0.,.5*c),t_eval=jnp.array([0.,.25*c,.5*c])),'basin.out').C_named('SNO')[-1]),4)
t('one Aeration (tank) on a day and an hour plant',g)
def g():
    tk=T2(A); p=gp2(tk,'d',1.); x=no2(p,1.); q=gp2(tk,'h',24.); return x,no2(q,24.),no2(p,1.)==x
t('one tank object on a day and an hour plant',g)
p=gp2(T2(A),'d',1.); gr=jax.grad(lambda th:p.solve((0.,.2),params=th,t_eval=jnp.array([0.,.2])).state[-1].sum())(p.default_parameters()); print('gradient finite',bool(np.isfinite(gr).all()))
