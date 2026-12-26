"""The dangerous side: a storm bypass whose limit is EXCEEDED whenever it flows and is reported as met. A tank follows so the plant has a state.
Bypass over 1900 m3/d; Q=1000+1000 sin(2 pi t); A=50+50 sin (dirty at the peak): while it flows sin>0.9, A>95. RIGHT p80 of the discharged water >= 95, by the closed form; limit 90."""
import sys; sys.path.insert(0,'/tmp/claude-0/s/258095737608/scratchpad/r6/gaps')
from gp import *
from aquakin import Limit
import math
print(aquakin.__file__)
def run(qe,ae,thr,L,T=10.,extra=None):
    p=aquakin.Plant('c',time_unit='d'); p.add_unit(ThresholdSplitter('sp',m,threshold=thr,threshold_port='over',remainder_port='on')); p.add_unit(aquakin.CSTRUnit('t1',m,40.,['in'],conditions={'T':293.15}))
    p.add_influent('feed',InfluentExpression(m,Q=qe,composition={"A":ae,"B":0.}),to='sp.in'); p.connect('sp.on','t1.in'); p.register_stream('bypass','sp.over')
    s=p.solve((0.,T),jnp.linspace(0,T,int(T*400)+1)); 
    for r in p.evaluate(s,settings=aquakin.EvaluationSettings(roles={'effluent':'t1'},limits=L)).compliance: print('  GOT',r.limit.basis,r.limit.period,round(r.value,3),'met' if r.passed else 'EXCEEDED')
print('1 dirty peaks: RIGHT every basis exceeds 90 (A 95-100 while flowing)')
run("1000+1000*sin(2*pi*t)","50+50*sin(2*pi*t)",1900.,(Limit('bypass','A',90.,basis='percentile',q=80),Limit('bypass','A',90.,basis='max'),Limit('bypass','A',90.,basis='percentile',q=80,period=1.)))
print('2 A=100 always, one wet day in ten (3000 m3/d against 1000): RIGHT every daily mean of discharged water 100, limit 50, 90th percentile')
run("1000+2000*step(t-4)*step(5-t)","100",2000.,(Limit('bypass','A',50.,basis='percentile',q=80,period=1.),Limit('bypass','A',50.,basis='percentile',q=80),Limit('bypass','A',50.,basis='mean')))
print('3 storage tank bypass, A=100+t: fills 200 m3 at (100-60) to the top, then overflows. Reads:')
p=aquakin.Plant('st',time_unit='d'); p.add_unit(StorageTank('st',m,200.,output_flow=60.)); p.add_influent('feed',InfluentExpression(m,Q="100",composition={"A":"200*exp(-t)","B":0.}),to='st.in')
s=p.solve((0.,8.),jnp.linspace(0,8,801)); b=p.stream(s,'st.bypass'); Q=np.asarray(b.Q); A=np.asarray(b.C)[:,0]; print('  bypass flows at',(Q>1e-6).mean(),'of the times; outlet A at no flow max',A[Q<1e-6].max(),'while flowing max',A[Q>1e-6].max(),'GOT',p.evaluate(s,settings=aquakin.EvaluationSettings(roles={'effluent':'st.out'},limits=(Limit('st.bypass','A',50.,basis='max'),))).compliance[0].value)
