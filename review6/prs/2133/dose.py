src=open('advice.py').read().split("adv(cs,ctl)")[0]; exec(src); import aquakin.plant as AP
C=lambda **k:jnp.asarray(a.influent(k,Q=1.).C).reshape(-1)[:a.n_species] 
RG=AP.Reagent(a,C(SS=4.0e5),'carbon')
def dose(sp=1.5,un=None,name='dose'):
    un=un or DosingUnit(name,RG,setpoint=sp,measured_species='SNO',sensor='tank',Kp=-.5,Ti=.1,flow_max=5.); p=Plant('w',time_unit='d'); p.add_unit(un); p.add_unit(CSTRUnit('tank',a,volume=800.,input_port_names=['in'],conditions={'T':293.15})); p.connect(f'{name}.out','tank.in'); p.add_influent('feed',a.influent({**F,'SNO':20.},Q=2000.),to=f'{name}.in'); return p
so=lambda p,params=None:round(float(p.solve((0.,.4),t_eval=ts,**({} if params is None else {'params':params})).state[-1].sum()),4)
p=dose(); print('dosing',so(p),so(dose(3.)),list(p.units),p._derived_units)
if p._derived_units:
    adv(dose,[*p._derived_units][0])
    q=dose(); so(q); q.units['dose'].setpoint=3.; print('advice on the unit',so(q)==so(dose(3.)))
    p.to_spec('dose.yaml') if 0 else None
    un=DosingUnit('dose',RG,setpoint=1.5,measured_species='SNO',sensor='tank',Kp=-.5,Ti=.1,flow_max=5.); t('one dosing unit on two plants',lambda:(lambda p,q:(so(p)==so(q),so(p)==so(dose())))(dose(un=un),dose(un=un)))
    d2=lambda:(un.__setattr__('setpoint',3.),so(dose(un=un)))[1]; t('same object, setpoint changed',d2)
# old solution after edits of unit, controller, tank
def T3(r=1000.): return ActivatedSludgeTank('basin',a,zones=[TankZone('anox',500.),TankZone('aer',800.,aerated=True)],conditions={'T':293.15},aeration=Aeration(do_setpoint=2.),internal_recycle=r)
tk=T3(); p=Plant('w',time_unit='d'); p.add_unit(tk); p.add_influent('feed',a.influent(F,Q=2000.),to='basin.in'); p.add_unit(IdealClarifier('cl',a,particulate_species=['XS','XB_H','XB_A'],underflow_Q=300.)) if 0 else None
s=p.solve((0.,.4),t_eval=ts); f=lambda:(lambda e:[round(float(e.energy['aeration']),6)])(evaluate_plant(p,s)); 
t('evaluate before',f); tk.internal_recycle=5000.; t('evaluate old solution after a tank edit',f); t('mass balance after a tank edit',lambda:str(type(p.mass_balance(s)).__name__) if hasattr(p,'mass_balance') else 'n/a'); t('solution.plant solved',lambda:len(s.plant.solve((0.,.1)).t)); tk.internal_recycle=1000.
p.units['basin_aer_aeration'].setpoint=1. ; t('evaluate old solution after a controller edit',f); t('plant.check',lambda:type(p.check()).__name__); t('check_units',lambda:type(p.check_units()).__name__); t('list_ports',lambda:len(p.list_ports()))
