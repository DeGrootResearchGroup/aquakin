"""asm1 tank -> translator -> asm3 tank -> translator -> asm1 polishing CSTR; evaluate, sludge, balance by hand.
RIGHT: every figure recomputed from saved unit states with each model's own contents."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *
a,b=mod('asm1'),mod('asm3'); print(list(b.species)); xa,xb=a.species_index,b.species_index; X=lambda *n:[s for s in n if s in b.species][0]
import dataclasses
O=dict(SI='SI',SS='SS',SO=X('SO','SO2'),SNH=X('SNH','SNH4'),SNO=X('SNO','SNOX','SNO3'),SALK=X('SALK','SHCO'),XI='XI',XS='XS',XB_H='XH',XB_A='XA'); TS=[s for s in('XSS','XTSS') if s in b.species]
def tcod(m): 
    from aquakin import canonical_content as cc; return np.array([float(c) for c in np.asarray([cc(m,'COD').get(s,0) if isinstance(cc(m,'COD'),dict) else 0 for s in m.species])])
class T:
    def __init__(s,src,dst,M): s.source_model=src; s.target_model=dst; s.M=jnp.asarray(M)
    def translate(s,C,digester_pH=None): return s.M@C
M1=np.zeros((len(b.species),len(a.species)))
for u,v in O.items(): M1[xb[v],xa[u]]=1.
M1[xb['XI'],xa['XP']]=1.
if TS:
    for s in('XI','XS','XB_H','XB_A','XP'): M1[xb[TS[0]],xa[s]]=.75
M1[xb[O['SNH']],xa['SND']]=1.
M2=np.zeros((len(a.species),len(b.species)))
for u,v in O.items(): M2[xa[u],xb[v]]=1.
M2[xa['XS'],xb['XSTO']]=1.
p=aquakin.Plant('two',time_unit='d'); C={'T':288.15}
p.add_unit(aquakin.CSTRUnit('t1',a,400.,['feed','ras'],conditions=C,aeration=aquakin.Aeration(kla=150.)))
p.add_unit(aquakin.CSTRUnit('t2',b,600.,['in'],conditions=C,aeration=aquakin.Aeration(kla=200.,species=O['SO'])))
p.add_unit(IdealClarifier('clar',b,underflow_Q=1030.,particulate_species=[q for q in b.species if q[0]=='X'])); p.add_unit(SetpointSplitter('ss',b,{'ras':1000.},remainder_port='was'))
p.add_influent('feed',InfluentExpression(a,**VAR),to='t1.feed'); p.connect('t1','t2',translator=T(a,b,M1)); p.connect('t2','clar'); p.connect('clar.underflow','ss'); p.connect('ss.ras','t1.ras',translator=T(b,a,M2))
p.register_stream('effluent','clar.overflow'); p.register_stream('wastage','ss.was'); p.register_stream('ras','ss.ras')
y=p.initial_state(overrides={'t1':a.concentrations(SEED),'t2':jnp.asarray(M1)@a.concentrations(SEED)})
s=p.solve((0.,2.),jnp.linspace(0,2,401),y0=y,balance=True); ev=p.evaluate(s,settings=aquakin.EvaluationSettings(indices=True)); print(ev); print(ev.effluent,ev.sludge,ev.energy,ev.notes); print(p.mass_balance(s).summary())
e,w=p.stream(s,'effluent'),p.stream(s,'wastage'); t=np.asarray(s.t); ta=lambda y:np.trapezoid(y,t)/2
c1,c2=np.asarray(s.unit_state('t1')),np.asarray(s.unit_state('t2'))
tss1=.75*sum(c1[:,xa[n]] for n in('XI','XS','XB_H','XB_A','XP')); 
from aquakin.plant import derived_TSS
tss2=c2[:,xb[TS[0]]] if TS else .75*0
W=np.asarray(w.Q)*np.asarray(w.C)[:,xb[TS[0]]]; E=np.asarray(e.Q)*np.asarray(e.C)[:,xb[TS[0]]]; I=ta(tss1*400+tss2*600)
print('RIGHT production',ta(W)/1e3,'SRT',I/(ta(W)+ta(E)),'MLSS',I/1000,'AE',8/1800*(150*400+200*600),'PE',ta(.008*np.asarray(p.stream(s,'ras').Q)+.05*np.asarray(w.Q)))
