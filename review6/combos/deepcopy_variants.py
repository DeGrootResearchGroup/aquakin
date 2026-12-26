"""A user copies a solved plant with copy.deepcopy, edits the copy, and solves; also pickles a solution.
RIGHT: a plant built fresh with the edited setting."""
import sys,os,copy,pickle; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *
print(aquakin.__file__); m=mod('asm1')
F=lambda: InfluentExpression(m,**VAR)
def end(p,y=None):
    s=p.solve((0.,.5),jnp.linspace(0,.5,13),y0=seedmlss(p,m,SEED) if y is None else y); e=p.stream(s,'effluent'); ev=p.evaluate(s); a=p.sludge_age(s); mb=p.mass_balance(s); return np.array([float(e.C_named('SNH')[-1]),float(e.C_named('SNO')[-1]),ev.effluent['TN']['mean'],ev.sludge['SRT'],ev.energy['total'],a.SRT,mb['COD'].imbalance,mb['N'].outflow]),s
def new(ed=None):
    p=line(m,F(),aer=aquakin.Aeration(do_setpoint=2.)); 
    if ed: ed(p)
    return p
def vol(p): p.units['aerobic'].volume=400.
def ras(p): p.units['ss'].output_port_flows={'ras':700.}
def aer(p): p.units['aerobic'].aeration=aquakin.Aeration(do_setpoint=.5)
def inf(p): p.influents['feed']=InfluentExpression(m,Q=700.,composition=FEED)
def inT(p): p.units['aerobic'].conditions['T']=283.15; p.units['anoxic'].conditions['T']=283.15
def cap(p): p.units['clar'].capture_efficiency=.99
base=new(); r0,s0=end(base); print('base',r0)
try: q=pickle.loads(pickle.dumps(s0)); print('pickle ok',float(q.plant.stream(q,'effluent').C_named('SNH')[-1]),r0[0])
except Exception as e: print('PICKLE',repr(e)[:200])
for ed in (vol,ras,aer,inf,inT,cap):
    R,_=end(new(ed))
    try: c=copy.deepcopy(base); ed(c); G,s=end(c); print(ed.__name__,'max rel',np.max(np.abs(G-R)[:6]/np.abs(R[:6])),'' if np.allclose(G[:6],R[:6],rtol=1e-6) else f'\n GOT {G}\n RIGHT {R}')
    except Exception as e: print(ed.__name__,'EXC',repr(e)[:300])
    try: c=copy.copy(base)
    except Exception as e: print('copy',repr(e)[:100])
r1,_=end(base); print('base unchanged',np.allclose(r1,r0,rtol=1e-9)); print('old sol unchanged',float(base.stream(s0,'effluent').C_named('SNH')[-1])==r0[0])
