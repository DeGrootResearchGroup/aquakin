"""feed (sinusoid) -> storage tank (bypass) -> dosed carbon under ammonia/nitrate control -> IFAS (DO control) -> MBR, second influent septage to MBR's mixer.
RIGHT: conservation from solver-integrated fluxes; evaluate figures vs hand integrals on a fine grid."""
import aquakin, jax.numpy as jnp, numpy as np
from aquakin.plant import *
m=aquakin.load_model('asm1')
p=aquakin.Plant('big',time_unit='d')
p.add_unit(StorageTank('eq',m,400.,output_flow=1000.,initial_fraction=0.7))
p.add_unit(MixerUnit('eqm',['o','b'],m))
p.add_unit(aquakin.CSTRUnit('anox',m,volume=500.,input_port_names=['in','rec'],conditions={'T':288.15}))
p.add_unit(DosingUnit('carbon',Reagent.from_species(m,SS=400000.),setpoint=2.,measured_species='SNO',sensor='anox',gain=1.0,Kp=-0.2,Ti=0.1,Tt=0.05,flow_offset=0.5,flow_min=0.,flow_max=3.))
p.add_unit(IFASUnit('ifas',m,volume=600.,input_port_names=['in'],specific_surface_area=500.,fill_fraction=0.3,biofilm_thickness=3e-4,n_layers=2,conditions={'T':288.15},aeration=aquakin.Aeration(do_setpoint=2.,kla_max=400.,alpha=0.6)))
p.add_unit(RatioSplitter('spl',m,{'rec':0.6,'fwd':0.4}))
p.add_unit(MixerUnit('mm',['a','s'],m))
p.add_unit(MBRUnit('mbr',m,volume=300.,waste_flow=60.,aeration=aquakin.Aeration(kla=120.),conditions={'T':288.15}))
comp=dict(SI=30.,SS=70.,XI=50.,XS=200.,XB_H=30.,SNH=30.,SND=7.,XND=10.,SALK=7.)
p.add_influent('feed',InfluentExpression(m,Q='1000+500*sin(2*pi*t)',composition={**comp,'SNH':'30+10*sin(2*pi*t-0.5)'}),to='eq')
p.add_influent('septage',InfluentExpression(m,Q='20+15*sin(4*pi*t)',composition=dict(SS=500.,XS=8000.,XI=3000.,SNH=100.,SALK=20.)),to='mm.s')
for a,b in (('eq.out','eqm.o'),('eq.bypass','eqm.b'),('eqm','anox.in'),('anox','carbon'),('carbon','ifas'),('ifas','spl'),('spl.rec','anox.rec'),('spl.fwd','mm.a'),('mm','mbr')): p.connect(a,b)
p.register_stream('effluent','mbr.permeate'); p.register_stream('wastage','mbr.waste'); p.register_stream('internal_recycle','spl.rec')
te=jnp.asarray(np.unique(np.r_[0,1.5,np.sort(np.random.default_rng(0).uniform(0,3,25)),3]))
I=aquakin.IntegratorConfig(colored_jacobian=False)
y0=p.solve(t_span=(0,5),t_eval=jnp.array([0.,5.]),integrator=I).state[-1]
co=p.solve(t_span=(0,3),t_eval=te,balance=True,y0=y0,integrator=I)
fi=p.solve(t_span=(0,3),t_eval=jnp.linspace(0,3,3001),y0=y0,integrator=I)
print(p.mass_balance(co).summary()); print(p.mass_balance(fi).summary()); print(p.mass_balance(fi).gas_detail,p.mass_balance(co).gas_detail)
S=aquakin.EvaluationSettings(indices=True,window=(1.5,3.))
def show(ev): print({k:(round(v['mean'],4),round(v['load'],4)) for k,v in ev.effluent.items()},ev.energy,ev.sludge,ev.dosing,ev.indices,ev.notes)
show(p.evaluate(co,settings=S)); show(p.evaluate(fi,settings=S))
# hand
i=np.asarray(fi.t)>=1.5-1e-9; t=np.asarray(fi.t)[i]; ta=lambda y:np.trapezoid(np.asarray(y)[i],t)/1.5
e=p.stream(fi,'effluent'); w=p.stream(fi,'wastage'); x=m.species_index
C=lambda s,n:np.asarray(s.C)[:,x[n]]
tss=lambda s:0.75*sum(C(s,n) for n in('XI','XS','XB_H','XB_A','XP')); cod=lambda s:sum(C(s,n) for n in('SI','SS','XI','XS','XB_H','XB_A','XP'))
tkn=lambda s:C(s,'SNH')+C(s,'SND')+C(s,'XND')+.086*(C(s,'XB_H')+C(s,'XB_A'))+.06*(C(s,'XP')+C(s,'XI'))
bod=lambda s:.25*(C(s,'SS')+C(s,'XS')+.92*(C(s,'XB_H')+C(s,'XB_A')))
Q=np.asarray(e.Q)
print('COD',ta(Q*cod(e))/ta(Q),ta(Q*cod(e))/1e3,'TKN',ta(Q*tkn(e))/ta(Q),'BOD',ta(Q*bod(e))/ta(Q))
print('EQI',ta(Q*(2*tss(e)+cod(e)+2*bod(e)+30*tkn(e)+10*C(e,'SNO')))/1e3)
print('sludge',ta(np.asarray(w.Q)*tss(w))/1e3)
import jax
sig=[p.signals_at(float(tt),fi.state[k]) for k,tt in enumerate(np.asarray(fi.t)) if k%50==0]
print({k:float(v) for k,v in sig[-1].items()})
kk=[k for k in sig[0] if 'kla' in k.lower() or 'do' in k.lower()]; dd=[k for k in sig[0] if 'dose' in k or 'carbon' in k]
t5=np.asarray(fi.t)[::50]; j=t5>=1.5-1e-9; tb=lambda y:np.trapezoid(np.asarray(y)[j],t5[j])/1.5
kla=np.array([float(s[kk[0]]) for s in sig]); d=np.array([float(s[dd[0]]) for s in sig]) if dd else None
print('AE',8/1800*(tb(kla)*.6*600+120*300),'mix',24*.005*(500+tb(kla<20)*600),'carbon',tb(d)*400 if dd else None)
r=p.stream(fi,'spl.rec'); print('PE',ta(.004*np.asarray(r.Q)+.05*np.asarray(w.Q)))
sol=sum(np.asarray([0.75*sum(np.asarray(fi.unit_state(u))[:,x[n]] for n in('XI','XS','XB_H','XB_A','XP'))*V for u,V in(('anox',500),('ifas',600),('mbr',300))]))
print('SRT',ta(sol)/1e3/(ta(np.asarray(w.Q)*tss(w))/1e3+ta(Q*tss(e))/1e3),'MLSS',ta(sol)/1400)
