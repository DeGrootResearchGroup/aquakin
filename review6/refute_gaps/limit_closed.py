"""Limits on streams that flow only at times. RIGHT from closed forms / the phase schedule, never from Q of the solution.
(a) A->B, k=2/d, batch-fed SBR in its repeating cycle: fill .1 d of A=50 at 1000 m3/d, react .3, decant .1. Mass at fill end M=m0 e^-k.1+Q Cf/k(1-e^-k.1).
(b) the SBR of docs/custom_flowsheets.md, asm1, limit TSS. (c) storm bypass over 1500 m3/d: Q=1000+1000 sin(2 pi t), C=100-50 sin(2 pi t) (dilute when it storms)."""
import sys; sys.path.insert(0,'/tmp/claude-0/s/258095737608/scratchpad/r6/gaps')
from gp import *
import math
from aquakin.plant import derived_TSS
import aquakin.plant.performance as pf
from aquakin import Limit
print(aquakin.__file__); k=2.
def lims(st,ch,x,al=.05): return (Limit(st,ch,x,basis='max'),Limit(st,ch,x,basis='percentile',q=95),Limit(st,ch,x,basis='time_above',allowed=al),Limit(st,ch,x,basis='mean'))
def show(p,s,L,w):
    ev=p.evaluate(s,settings=aquakin.EvaluationSettings(window=w,roles={'effluent':L[0].stream},channels=(L[0].channel,),limits=L)); 
    for r in ev.compliance: print('   GOT',r.limit.basis,round(r.value,3),'met' if r.passed else 'EXCEEDED','time_over',round(r.time_over,3))
    print('   notes',ev.notes)
# a
p=aquakin.Plant('a',time_unit='d'); PH=[SBRPhase('fill',.1,feed=True),SBRPhase('react',.3),SBRPhase('decant',.1,decant=True)]
p.add_unit(SBRUnit('sbr',m,PH,full_volume=200.,feed_flow=1000.,decant_flow=1000.,settling=InterfaceSettling(400.,200.),initial_fraction=.5,feed='batch',conditions={'T':293.15}))
p.add_influent('feed',InfluentExpression(m,Q="1000*(1-step(mod(t,0.5)-0.1))",composition={"A":50.,"B":0.}),to='sbr.feed'); p.register_stream('effluent','sbr.effluent')
m0=0.
for _ in range(60):
    M=m0*math.exp(-k*.1)+1000*50/k*(1-math.exp(-k*.1)); c1=M/200*math.exp(-k*.3); m0=100*c1*math.exp(-k*.1)
c2=c1*math.exp(-k*.1); f=lambda q:c1*math.exp(-k*.1*(1-q))
s=p.solve((0.,8.),jnp.linspace(0,8,1601)); e=p.stream(s,'effluent')
print('(a) RIGHT while discharging: max',round(c1,3),'p95',round(f(.95),3),'over 16: 0; mean',round((c1-c2)/(k*.1),3),'| tank peak at the end of the fill',round(M/200,3))
L=lims('effluent','A',16.); show(p,s,L,(4.,8.))
def fixed(t,Q,values,limit,unit='',*,load_scale=1.0,_o=pf.check_limit):
    from dataclasses import replace as R
    r=_o(t,Q,values,limit,unit,load_scale=load_scale)
    if limit.basis in('mean','load') or limit.period is not None: return r
    t,Q,v=(np.asarray(x,float) for x in (t,Q,values)); g=np.diff(t); w=np.zeros(t.size); w[:-1]+=g/2; w[1:]+=g/2; on=Q>1e-6; w=w[on]; v=v[on]
    if limit.basis=='max': x=v.max()
    elif limit.basis=='time_above': x=w[v>limit.max].sum()/w.sum()
    else: o=np.argsort(v); c=np.cumsum(w[o])-w[o]/2; x=np.interp(limit.q/100*w.sum(),c,v[o])
    b=limit.allowed if limit.basis=='time_above' else limit.max
    return R(r,value=float(x),passed=bool(x<=b),margin=float(b-x))
o=pf.check_limit; pf.check_limit=fixed; print('  with zero-flow times left out:'); show(p,s,L,(4.,8.)); pf.check_limit=o
# c
p=aquakin.Plant('c',time_unit='d'); p.add_unit(ThresholdSplitter('sp',m,threshold=1500.,threshold_port='over',remainder_port='on')); p.add_influent('feed',InfluentExpression(m,Q="1000+1000*sin(2*pi*t)",composition={"A":"100-50*sin(2*pi*t)","B":0.}),to='sp.in'); p.register_stream('bypass','sp.over')
s=p.solve((0.,2.),jnp.linspace(0,2,2001)); x=lambda q:100-50*math.sin(math.pi/6+0) # A at the start of the overflow
print('(c) bypass flows when sin>0.5: A in 50..75; RIGHT max 75, p95 ',round(100-50*math.sin(math.pi/6+.05*math.pi/3),2),'over 80: 0'); show(p,s,lims('bypass','A',80.),(0.,2.))
print('   daily-percentile, period .5 d (second half of each day has no overflow):'); show(p,s,(Limit('bypass','A',40.,basis='percentile',q=40,period=.5),),(0.,2.))
# b
a=aquakin.load_model('asm1'); feed={"SI":30.,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.}
PH=[SBRPhase("fill",.1,feed=True),SBRPhase("react",.3,kla=240.),SBRPhase("settle",.1,settle=True),SBRPhase("decant",.1,decant=True),SBRPhase("idle",.05)]
p=aquakin.Plant('b',time_unit='d'); p.add_unit(SBRUnit("sbr",a,PH,full_volume=1000.,feed_flow=5000.,decant_flow=5000.,settling=InterfaceSettling(v_settle=400.,area=200.),particulate_species=["XI","XS","XB_H","XB_A","XP","XND"],initial_fraction=.5,conditions={"T":293.15},feed="storage",storage_volume=600.))
p.add_influent('feed',a.influent(feed,Q=769.),to='sbr.feed'); p.register_stream('effluent','sbr.effluent')
s=p.solve((0.,6.5),jnp.linspace(0,6.5,1301)); e=p.stream(s,'effluent'); t=np.asarray(s.t); ph=np.mod(t+1e-9,.65); on=(ph>.5005)&(ph<.5995); T=np.asarray(derived_TSS(e.C,a)); 
print('(b) docs SBR: RIGHT by the schedule: TSS while decanting max',T[on].max().round(2),'p95',np.percentile(T[on],95).round(2),'; outside the decant, max',T[~on].max().round(1)); show(p,s,lims('effluent','TSS',30.),(0.,6.5))
for lo,hi,n in ((0,.1,'fill'),(.1,.4,'react'),(.4,.5,'settle'),(.5,.6,'decant'),(.6,.65,'idle')): j=(ph>lo+.001)&(ph<hi-.001)&(t>5.8); print('   phase',n,'outlet TSS',T[j].min().round(2),T[j].max().round(2),'Q',np.asarray(e.Q)[j].max())
