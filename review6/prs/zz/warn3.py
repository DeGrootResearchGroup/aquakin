import warnings; warnings.simplefilter('ignore')
import os,aquakin,jax.numpy as jnp,numpy as np,inspect
from aquakin.plant import *; from aquakin import *
src=open('mine.py').read(); exec(src[src.index("T=os.environ"):src.index("def fit(")])
def fit(tag,start,truth,free,base=None,**o):
    p=three(*start); v=p.default_parameters(); y0=p.initial_state()*0.; q=v
    for n,x in truth.items(): q=q.at[p.parameter_index(n)].set(x)
    s=p.solve((0.,2.),t_eval=te,params=q,y0=y0); st=['ta.out','tb.out','tc.out']; ob=jnp.stack([p.stream(s,k).C_named('SI') for k in st],1)
    kw={}
    if base:
        b=v
        for n,x in base.items(): b=b.at[p.parameter_index(n)].set(x)
        kw['params']=b
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: r=p.calibrate(ob,te,free,observables=[(k,['SI']) for k in st],t_span=(0.,2.),y0=y0,optimizer=OptimizerConfig(**o),**kw); res=[round(float(r.params[p.parameter_index(n)]),4) for n in free]
        except Exception as e: res=type(e).__name__+str(e)[:200]
    print(T,tag,res,'truth',truth,'| warnings',[str(x.message)[:200] for x in w if 'x64' not in str(x.message)],flush=True)
fit('a from .3/.3',(.3,.3),{'split.a':.5},['split.a'])
fit('both, bounds (0,1)',(.3,.3),{'split.a':.5,'split.b':.2},['split.a','split.b'],bounds={'split.a':(0.,1.),'split.b':(0.,1.)})
fit('both, bounds (0,2)',(.3,.3),{'split.a':.5,'split.b':.2},['split.a','split.b'],bounds={'split.a':(0.,2.)})
fit('a=.8 with b=.1 given in params',(.3,.3),{'split.a':.8,'split.b':.1},['split.a'],base={'split.a':.5,'split.b':.1})
fit('a=.6 with b=.5 given in params',(.3,.3),{'split.a':.45,'split.b':.5},['split.a'],base={'split.b':.5})
fit('ends on .6 with b=.5 held (sum 1.1)',(.3,.3),{'split.a':.95,'split.b':.05},['split.a'],base={'split.b':.5})
