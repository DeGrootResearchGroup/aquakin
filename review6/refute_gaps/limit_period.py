"""A percentile of daily means of a bypass that flows on two days in ten. A=100 always, so RIGHT for any day it flows is 100 (limit 50: exceeded)."""
import sys; sys.path.insert(0,'/tmp/claude-0/s/258095737608/scratchpad/r6/gaps')
from gp import *
from aquakin import Limit
from aquakin.plant.performance import limit_inputs,limit_periods
print(aquakin.__file__)
for tag,qe,q in (('smooth storm','1000+2000*exp(0-((mod(t,5)-2.5)/0.1)*((mod(t,5)-2.5)/0.1))',None),):
    p=aquakin.Plant('c',time_unit='d'); p.add_unit(ThresholdSplitter('sp',m,threshold=2000.,threshold_port='over',remainder_port='on')); p.add_unit(aquakin.CSTRUnit('t1',m,40.,['in'],conditions={'T':293.15}))
    p.add_influent('feed',InfluentExpression(m,Q=qe,composition={"A":100.,"B":0.}),to='sp.in'); p.connect('sp.on','t1.in'); p.register_stream('bypass','sp.over')
    s=p.solve((0.,10.),jnp.linspace(0,10,961)); L=Limit('bypass','A',50.,basis='percentile',q=70,period=1.)
    r=p.evaluate(s,settings=aquakin.EvaluationSettings(roles={'effluent':'t1'},limits=(L,Limit('bypass','A',50.,basis='mean',period=1.)))).compliance; t,Q,v,u,z=limit_inputs(p,s,p.default_parameters(),L); lp=limit_periods(t,Q,v,L); print(tag,'daily means',lp.means.round(1),'flowing',(Q>1e-6).mean().round(3),'GOT p70',r[0].value,r[0].passed,'worst day',r[1].value,r[1].passed)
