import warnings; warnings.simplefilter('ignore')
import copy; exec(open('z.py').read().split('def t(n,f)')[0]); from aquakin.plant import *
p=Plant('w',time_unit='d'); p.add_unit(CSTRUnit('t',model=a,volume=1000.,input_port_names=['in'],conditions={'T':293.15},aeration=Aeration(kla=120.))); p.add_influent('f',a.influent(F,Q=2000.),to='t.in')
def try_(n,f):
    try: print(n,f(),flush=True)
    except Exception as e: print(n,type(e).__name__,str(e)[:120],flush=True)
try_('copy before a check',lambda:type(copy.deepcopy(p)).__name__); p.check(); try_('copy after check()',lambda:type(copy.deepcopy(p)).__name__)
s=p.solve((0.,.2),t_eval=jnp.array([.2])); try_('copy after solve()',lambda:float(copy.deepcopy(p).solve((0.,.2),t_eval=jnp.array([.2])).state[-1,10])-float(s.state[-1,10])); try_('copy of the solution',lambda:type(copy.deepcopy(s)).__name__)
