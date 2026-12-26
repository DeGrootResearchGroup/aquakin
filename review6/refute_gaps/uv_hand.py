"""Water over the UV unit's capacity goes round it. RIGHT: organisms as counts per day, by hand. Then what a user could do."""
import sys; sys.path.insert(0,'/tmp/claude-0/s/258095737608/scratchpad/r6/gaps')
from gp import *
import warnings; print(aquakin.__file__)
def pl(way,by=None):
    p=aquakin.Plant('uv',time_unit='d'); p.add_unit(aquakin.CSTRUnit('t1',m,40.,['in'],conditions={'T':293.15})); p.add_unit(ThresholdSplitter('sp',m,threshold=900.,threshold_port='by',remainder_port='on'))
    p.add_unit(UVUnit('uv',m,volume=.05,intensity=10.,d10=10.,inlet_density=1e6)); p.add_unit(MixerUnit('mx',['a','b'],m)); p.add_influent('feed',m.influent({'A':5.},Q=1000.),to='t1.in')
    p.connect('t1','sp.in'); p.connect('sp.on','uv.in'); p.connect('uv.out','mx.a')
    if by is None: p.connect('sp.by','mx.b')
    elif by=='front': pass
    else: p.add_unit(by); p.connect('sp.by',by.name+'.in'); p.connect(by.name+'.out','mx.b')
    return p
L=10*.05/900*86400/10; R=(900*1e6*10**-L+100*1e6)/1000
def go(tag,by=None):
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always'); p=pl(tag,by); c=p.check(); s=p.solve((0.,2.),jnp.linspace(0,2,3)); print(tag,'GOT',float(p.stream(s,'mx.out').org[-1]),'RIGHT',R,'log removal GOT',round(float(np.log10(1e6/p.stream(s,'mx.out').org[-1])),2),'RIGHT',round(float(np.log10(1e6/R)),2),'| warnings',[str(x.message)[:80] for x in w],'issues',c.unit_issues,'| org of the bypass',p.stream(s,'sp.by').org)
    except Exception as e: print(tag,type(e).__name__,str(e)[:200])
go('plain')
for kw in (dict(intensity=0.,d10=10.),dict(intensity=1e-12,d10=10.),dict(intensity=10.,d10=1e30),dict(intensity=10.,d10=10.,max_log=0.)): 
    try: go('bypass through a UVUnit '+str(kw),UVUnit('dummy',m,volume=.05,inlet_density=1e6,**kw))
    except Exception as e: print(kw,type(e).__name__,str(e)[:150])
try: m.influent({'A':5.},Q=1.,org=1e6)
except Exception as e: print('influent(org=):',type(e).__name__,str(e)[:100])
