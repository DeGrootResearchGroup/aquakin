"""Scripts that were right on main: does the PR refuse them? And each refused edit: was it really ignored, does the advice work?"""
import warnings,copy,pickle,numpy as np,jax,jax.numpy as jnp,aquakin,tempfile,dataclasses,time
from pathlib import Path
from aquakin.plant import *
warnings.simplefilter('ignore'); print(aquakin.__file__); a=aquakin.load_model('asm1'); D=Path(tempfile.mkdtemp()); rep=dataclasses.replace
F={"SS": 60.0, "XS": 100.0, "XB_H": 300.0, "XB_A": 30.0, "SNO": 5.0, "SNH": 30.0,"SALK": 7.0}; ts=jnp.array([0.,.2,.4])
def t(n,f):
    try: print(f'{n:58}',f(),flush=True)
    except Exception as e: print(f'{n:58}','RAISED',type(e).__name__,str(e)[:420],flush=True)
def cs(sp=2.,aer=None,name='tank',plant=None,Q=2000.):
    p=plant or Plant('w',time_unit='d'); p.add_unit(CSTRUnit(name,a,volume=800.,input_port_names=['in'],conditions={'T':293.15},aeration=aer or Aeration(do_setpoint=sp))); p.add_influent('feed',a.influent(F,Q=Q),to=f'{name}.in'); return p
so=lambda p,params=None:round(float(p.solve((0.,.4),t_eval=ts,**({} if params is None else {'params':params})).state[-1,a.species_index['SO']]),6)
R={s:so(cs(s)) for s in (1.,2.,3.)}; print('RIGHT, fresh plants, SO at set-point',R)
ctl='tank_aeration'
p=cs(); so(p); c=p.units[ctl]; print('controller',type(c).__name__,sorted(k for k in vars(c) if not k.startswith('_')))
for k,v in (('setpoint',1.),('Kp',5.),('Ti',.5),('bias',3.),('output_max',50.),('integrate',False)):
    def g(k=k,v=v):
        p=cs(); b=so(p); c=p.units[ctl]
        if not hasattr(c,k): return 'no such setting'
        setattr(c,k,v); x=so(p); return ('IGNORED' if x==b else 'took effect',x)
    t(f'edit of the derived controller .{k} between solves',g)
def g():
    p=cs(); so(p); p.units[ctl].setpoint=1.; p.units[ctl].setpoint=2.; return so(p)==R[2.]
t('controller edit made and undone, solve',g)
def g():
    p=cs(); so(p); u=p.units['tank']; u.aeration=rep(u.aeration,do_setpoint=1.); return so(p)==R[1.]
t('advice 1: change the loop on the unit',g)
t('advice 2: parameter_values on the solve',lambda:(lambda p:(so(p),so(p,p.parameter_values({f'{ctl}.setpoint':1.})),so(p)))(cs()))
def g():
    p=cs(); so(p); u=p.units['tank']; u.aeration=rep(u.aeration,do_setpoint=1.); x=so(p); y=so(p,p.parameter_values({f'{ctl}.setpoint':3.})); return x==R[1.],y==R[3.],so(p)==R[1.]
t('loop to 1, then parameter 3, then plain',g)
def g():
    p=cs(); so(p); p.units[ctl].setpoint=1.; u=p.units['tank']; u.aeration=rep(u.aeration,do_setpoint=1.); return so(p)==R[1.]
t('controller edited to 1 AND loop changed to 1',g)
def g():
    p=cs(); so(p); p.units[ctl].setpoint=1.; u=p.units['tank']; u.aeration=rep(u.aeration,do_setpoint=3.); return so(p)==R[3.]
t('controller edited to 1, loop changed to 3',g)
def g():
    p=cs(); so(p); p.units[ctl].setpoint=1.
    try: so(p)
    except Exception as e: pass
    u=p.units['tank']; u.aeration=rep(u.aeration,do_setpoint=1.); return so(p)==R[1.]
t('refused, then advice followed (controller left edited)',g)
def g():
    A=Aeration(do_setpoint=2.); p,q=cs(aer=A),cs(aer=A,Q=3000.); x=so(p); y=so(q); x2=so(p); y2=so(q); return x==x2==R[2.],y==y2
t('one Aeration object in two plants',g)
def g():
    A=Aeration(do_setpoint=2.); p=cs(aer=A); so(p); q=cs(aer=A); q.units['tank'].aeration=rep(A,do_setpoint=1.); return so(q)==R[1.],so(p)==R[2.]
t('Aeration shared, loop changed on one',g)
def g():
    p=cs(); so(p); q=copy.deepcopy(p); q.units['tank'].aeration=rep(q.units['tank'].aeration,do_setpoint=1.); return so(q)==R[1.],so(p)==R[2.]
t('deepcopy, edit the copy, solve both',g)
def g():
    p=cs(); q=copy.deepcopy(p); return so(q)==R[2.],so(p)==R[2.]
t('deepcopy before any solve',g)
def g():
    p=cs(); s=p.solve((0.,.4),t_eval=ts); q=s.plant if hasattr(s,'plant') else None; return 'solution has plant '+str(q is not None), None if q is None else so(q)==R[2.]
t('the plant of a solution solved again',g)
def T(r=1000.,**k): return ActivatedSludgeTank('basin',a,**{**dict(zones=[TankZone('anox',500.),TankZone('aer',800.,aerated=True)],conditions={'T':293.15},aeration=Aeration(do_setpoint=2.),internal_recycle=r),**k})
def gp(tk): p=Plant('w',time_unit='d'); p.add_unit(tk); p.add_influent('feed',a.influent(F,Q=2000.),to='basin.in'); return p
no=lambda p:round(float(p.stream(p.solve((0.,.4),t_eval=ts),'basin.out').C_named('SNO')[-1]),6); G=no(gp(T()))
t('tank plant: deepcopy, solve both',lambda:(lambda p:(no(copy.deepcopy(p))==G,no(p)==G))(gp(T())))
def g():
    p=gp(T()); no(p); q=copy.deepcopy(p); q.units['basin_anox'].volume=900.; x=no(q); return x==no(gp(T(zones=[TankZone('anox',900.),TankZone('aer',800.,aerated=True)]))),no(p)==G
t('tank plant: deepcopy, edit a zone of the copy',g)
def g():
    tk=T(); p=gp(tk); no(p); c={'T':283.15}; tk.conditions['T']=283.15; return no(p),G
t('tank.conditions[T] assigned in place after add',g)
def g():
    c={'T':293.15}; tk=T(conditions=c); p=gp(tk); x=no(p); c['T']=283.15; q=gp(T(conditions=c)); return no(q),no(p)==x
t('one conditions dict reused, changed for the next plant',g)
def g():
    z=[TankZone('anox',500.),TankZone('aer',800.,aerated=True)]; tk=T(zones=z); p=gp(tk); x=no(p); z[0]=TankZone('anox',900.); q=gp(T(zones=z)); return no(q),no(p)==x
t('one zones list reused, changed for the next plant',g)
def g():
    A=Aeration(do_setpoint=2.); tk=T(aeration=A); p=gp(tk); no(p); x=no(p); q=Plant('h',time_unit='h'); q.add_unit(T(aeration=A)); q.add_influent('feed',a.influent(F,Q=2000./24),to='basin.in'); y=round(float(q.stream(q.solve((0.,9.6),t_eval=ts*24),'basin.out').C_named('SNO')[-1]),4); return x==G,y,round(G,4),no(p)==G
t('one Aeration (tank) on a day and an hour plant',g)
def g():
    tk=T(); p=gp(tk); q=gp(tk); return no(p)==G,no(q)==G,no(p)==G
t('one tank object on two plants, unedited',g)
def g():
    tk=T(); p=gp(tk); no(p); p.set_temperature(10.); x=no(p); q=gp(tk); return x!=G,no(q)==G,no(p)==x
t('set_temperature on one of two plants sharing the tank',g)
def g():
    tk=T(); p=gp(tk); no(p); tk.internal_recycle=5000.; tk.internal_recycle=1000.; return no(p)==G
t('tank edit made and undone',g)
def g():
    tk=T(); p=gp(tk); no(p); tk.internal_recycle=5000.; p.units['basin_recycle'].output_port_flows={'internal_recycle':5000.}; return no(p)==no(gp(T(5000.)))
t('tank edited and the pump edited alike',g)
def g():
    p=gp(T()); no(p); p.units['basin_aer'].aeration=rep(p.units['basin_aer'].aeration,do_setpoint=1.); x=no(p); p.units['basin_aer'].volume=900.; y=no(p); return x==no(gp(T(aeration=Aeration(do_setpoint=1.)))),y==no(gp(T(aeration=Aeration(do_setpoint=1.),zones=[TankZone('anox',500.),TankZone('aer',900.,aerated=True)])))
t('edit, solve, second edit (zones)',g)
def g():
    p=gp(T()); no(p); f=D/'z.yaml'; p.to_spec(f); q=Plant.from_spec(f); no(q); q.units['basin_anox'].volume=900.; x=no(q); q.to_spec(f); return x==no(Plant.from_spec(f))
t('from_spec, edit, save, reopen',g)
def g():
    p=gp(T()); return round(float(jax.grad(lambda k:p.solve((0.,.4),params=p.default_parameters().at[p.parameter_index['asm1.muH'] if hasattr(p,'parameter_index') else 0].set(k)).state[-1].sum())(6.)),4)
t('gradient through a solve of a tank plant',g)
# dosing with a loop
for nm in ('DosingUnit',):
    import aquakin.plant as AP; print(nm,hasattr(AP,nm),[f.name for f in dataclasses.fields(getattr(AP,nm))] if hasattr(AP,nm) else '')
