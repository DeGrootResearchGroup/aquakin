"""Over all table models: which are said to be on two clocks, against the clock each was meant to have; then solve, steady state, jit, 0.6.0-like plants: warned once and named."""
import warnings,tempfile,os; warnings.simplefilter('ignore')
src=open('rule.py').read().split("def fix(")[0]; exec(src); from cases import C
from aquakin.utils.units import rate_clocks
def cl(y):
    p=os.path.join(tempfile.mkdtemp(),'m.yaml'); open(p,'w').write(y)
    try: m=aquakin.load_model_from_file(p); return m,sorted(rate_clocks(m)[0])
    except Exception as e: return None,str(e)[-80:]
A=[(n,Y(rx,c),t) for n,(rx,c,t) in D.items()]+[(n,y,t) for n,(y,t) in C.items()]; two=0; miss=[]
for n,y,t in A:
    m,c=cl(y)
    if m is None: continue
    if len(c)>1: two+=1; print('FALSE ALARM' if t!='mixed' else 'ok warns   ',n,c,'meant',t)
    elif t=='mixed': miss.append((n,c))
print(len(A),'models,',two,'said to be on two clocks; mixed but silent:',miss)
import jax,jax.numpy as jnp; from aquakin.plant import *
m,_=cl(Y([("k*[A]",{"k":(1.,"1/d")}),("q*[A]",{"q":(1.,"1/h")})],None))
def P():
    p=Plant('w',time_unit='d'); p.add_unit(CSTRUnit('t',model=m,volume=10.,input_port_names=['in'],conditions={k:293.15 for k in getattr(m,'conditions_required',[])})); p.add_influent('f',InfluentSeries.constant(m,{'A':1.},Q=10.),to='t.in'); return p
def w(f):
    with warnings.catch_warnings(record=True) as c:
        warnings.simplefilter('always')
        try: f()
        except Exception as e: return type(e).__name__+str(e)[:120]
    return [str(x.message)[:230] for x in c if 'time unit' in str(x.message)]
p=P(); print('solve',w(lambda:p.solve((0.,1.),t_eval=jnp.array([1.])))); print('second',w(lambda:p.solve((0.,1.),t_eval=jnp.array([1.]))))
q=P(); print('steady_state first',len(w(lambda:q.steady_state()))); r=P(); print('inside jit first',w(lambda:jax.jit(lambda v:r.solve((0.,1.),t_eval=jnp.array([1.]),params=v).state)(r.default_parameters()))); z=P(); print('check only',len(w(lambda:z.check())),[str(i)[:150] for i in z.check().unit_issues])
