"""An SBR (wasting sludge) followed by a 400 m3 polishing CSTR: evaluate SRT, HRT, F:M, MLSS count only the CSTR.
RIGHT: hand SRT = (solids in SBR + CSTR) / (wasted + effluent), time averages of 1-min saved states and flows (last line)."""
import aquakin, jax.numpy as jnp, numpy as np
from aquakin.plant import *
from aquakin.plant import InterfaceSettling
m=aquakin.load_model('asm1'); h=1/24
ph=[SBRPhase('fill',1*h,feed=True,mixed=True),SBRPhase('react',3*h,kla=100.),SBRPhase('waste',.5*h,waste=True,mixed=True),SBRPhase('settle',.5*h,settle=True),SBRPhase('decant',1*h,decant=True)]
part=['XI','XS','XB_H','XB_A','XP','XND']
p=aquakin.Plant('s',time_unit='d')
p.add_unit(SBRUnit('sbr',m,ph,full_volume=1000.,feed_flow=4800.,decant_flow=4320.,waste_flow=960.,settling=InterfaceSettling(v_settle=400.,area=200.),particulate_species=part,initial_fraction=0.5,conditions={'T':293.15},feed='storage',storage_volume=1500.))
p.add_unit(aquakin.CSTRUnit('polish',m,volume=400.,input_port_names=['in'],conditions={'T':293.15},aeration=aquakin.Aeration(kla=50.)))
comp=dict(SI=30.,SS=70.,XI=50.,XS=200.,XB_H=30.,SNH=30.,SND=7.,XND=10.,SALK=7.)
p.add_influent('feed',InfluentSeries.constant(m,Q=800.,**comp),to='sbr.feed')
p.connect('sbr.effluent','polish'); p.effluent_endpoint='polish.out'; p.register_stream('wastage','sbr.waste')
for te in (jnp.linspace(0,3,37),jnp.linspace(0,3,4321)):
    s=p.solve(t_span=(0,3),t_eval=te,balance=True)
    e=p.evaluate(s,settings=aquakin.EvaluationSettings(window=(1.0,2.5),indices=True)); print({k:(v['mean'],v['load']) for k,v in e.effluent.items()},e.energy,e.sludge,e.indices,e.notes)
    print(p.mass_balance(s).summary())
E=te
i=(np.asarray(s.t)>=1)&(np.asarray(s.t)<=2.5); t=np.asarray(s.t)[i]
S=np.asarray(s.unit_state('sbr')); w=np.array([0.75 if q in('XI','XS','XB_H','XB_A','XP') else 0 for q in m.species])
V=S[:,m.n_species]; Msbr=(S[:,:13]@w)*V; Mp=np.asarray(s.unit_state('polish'))@w*400
W=p.stream(s,'wastage'); F=p.stream(s,'polish.out')
ta=lambda y:np.trapezoid(y[i],t)/1.5
wl=ta(np.asarray(W.Q)*(np.asarray(W.C)@w)); fl=ta(np.asarray(F.Q)*(np.asarray(F.C)@w))
print('hand: solids SBR',ta(Msbr)/1e3,'polish',ta(Mp)/1e3,'wasted',wl/1e3,'effluent',fl/1e3,'SRT both',(ta(Msbr)+ta(Mp))/(wl+fl),'MLSS polish',ta(Mp)/400)
