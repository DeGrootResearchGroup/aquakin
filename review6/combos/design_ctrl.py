"""steady_state(design=influent) with DO loop, nitrate loop, feedback dose, varying influent; and its steady operating sensitivity.
RIGHT: a fresh plant whose influent is the overridden one; sensitivity by central differences over fresh plants."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *
m=mod('asm1'); C={'T':288.15}
def build(feed):
    q=aquakin.Plant('q',time_unit='d')
    q.add_unit(aquakin.CSTRUnit('anoxic',m,300.,['feed','ras','rec'],conditions=C)); q.add_unit(DosingUnit('dose',Reagent.from_species(m,SS=400000.),setpoint=8.,measured_species='SNO',sensor='aerobic',Kp=-.1,Ti=.1,Tt=.05,flow_offset=.3,flow_max=3.)); q.add_unit(aquakin.CSTRUnit('aerobic',m,700.,['in'],conditions=C,aeration=aquakin.Aeration(do_setpoint=1.5)))
    q.add_unit(SetpointSplitter('sp',m,{},remainder_port='fwd',flow_signals={'rec':'Qa'})); q.add_unit(IdealClarifier('clar',m,underflow_Q=1030.)); q.add_unit(SetpointSplitter('ss',m,{'ras':1000.},remainder_port='was'))
    q.add_unit(PIController('pi',m,measured_species='SNO',setpoint=1.,Kp=500.,Ti=.05,Tt=.03,offset=2000.,out_min=0.,out_max=5000.,signal_name='Qa'))
    q.add_influent('feed',feed,to='anoxic.feed')
    for a,b in (('anoxic','dose'),('dose','aerobic'),('aerobic','sp'),('sp.fwd','clar'),('sp.rec','anoxic.rec'),('clar.underflow','ss'),('ss.ras','anoxic.ras'),('anoxic.out','pi.measured')): q.connect(a,b)
    return q
def feed(k=1.,Q=1000.,T=None): return m.influent({**FEED,'SNH':31.56*k},Q=Q,T=T)
p=build(InfluentExpression(m,**VAR,T='288+2*sin(2*pi*t)')); y=seedmlss(p,m,SEED)
for k,Q,T in ((1.,1000.,288.),(1.3,900.,284.)):
    g=p.steady_state(y0=y,design={'influent':{'feed':{'Q':Q,'C':m.concentrations({**{s:0. for s in m.species},**FEED,'SNH':31.56*k}),'T':T}}}); q=build(feed(k,Q,T)); r=q.steady_state(y0=y)
    print(k,Q,T,g.converged,r.converged,'max rel',float(np.max(np.abs(np.asarray(g.state-r.state))/np.maximum(np.abs(np.asarray(r.state)),1e-3))),'signals',p.signals_at(0.,g.state),q.signals_at(0.,r.state))
q=build(feed(1.,1000.,288.)); r=q.steady_state(y0=y,tol=1e-10); i=[n for n,_ in enumerate(np.asarray(r.state))][:]
print([k for k in q.influents])
import inspect; print(inspect.getdoc(aquakin.Plant.steady_state_sensitivity)[1200:3600])
