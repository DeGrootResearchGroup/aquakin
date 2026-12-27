"""Three reasonable inputs on my own plant (asm1). 1: a three-way splitter's two fractions fitted with (0,1) bounds, truth .5/.2 and .75/.1. 2: an ordinary tank's own outlet as the feed of another plant. 3: a tank volume fitted in (0,1000), truth 130."""
import warnings; warnings.simplefilter('ignore')
import os,aquakin,jax.numpy as jnp,numpy as np
from aquakin import OptimizerConfig
from aquakin.plant import *
T=os.environ['TREE']; A=aquakin.load_model('asm1'); i=A.species_index['SI']; te=jnp.linspace(0.,2.,9)
def say(n,f):
    try: print(T,n,f(),flush=True)
    except Exception as e: print(T,n,type(e).__name__,str(e)[:330],flush=True)
def tank(n,V): return CSTRUnit(n,A,volume=V,input_port_names=['in'],conditions={'T':293.15})
def three(a,b):
    p=Plant('w',time_unit='d'); p.add_unit(RatioSplitter('split',{'a':a,'b':b},remainder_port='c')) if False else p.add_unit(RatioSplitter('split',A,{'a':a,'b':b,'c':1-a-b}))
    for n in 'abc': p.add_unit(tank('t'+n,100.)); p.connect('split.'+n,f't{n}.in')
    p.add_influent('feed',A.influent(dict(SI=100.),Q=100.),to='split.'+p.units['split'].input_ports[0]); return p
def fit(p,truth,streams,**o):
    v=p.default_parameters(); y0=p.initial_state()*0.
    q=v
    for n,x in truth.items(): q=q.at[p.parameter_index(n)].set(x)
    s=p.solve((0.,2.),t_eval=te,params=q,y0=y0); ob=jnp.stack([p.stream(s,k).C_named('SI') for k in streams],1)
    r=p.calibrate(ob,te,list(truth),observables=[(k,['SI']) for k in streams],t_span=(0.,2.),y0=y0,optimizer=OptimizerConfig(**o)); return [round(float(r.params[p.parameter_index(n)]),4) for n in truth],'true',list(truth.values()),'converged',r.converged
for t in ((.5,.2),(.75,.1)):
    d={'split.a':t[0],'split.b':t[1]}
    for nm,o in (('bounds (0,1)',dict(bounds={k:(0.,1.) for k in d})),('no bounds',{})): say(f'1 fractions {t} {nm}',lambda:fit(three(.3,.3),d,['ta.out','tb.out'],**o))
def own():
    p=Plant('w',time_unit='d'); p.add_unit(CSTRUnit('a',A,volume=1000.,input_port_names=['in'],conditions={'T':293.15},aeration=Aeration(kla=100.))); p.add_influent('f',A.influent(dict(SI=30.,SS=60.,XS=200.,XB_H=30.,SNH=5.,SALK=7.),Q=1000.),to='a.in')
    s=p.solve((0.,3.),t_eval=jnp.linspace(0.,3.,61)); st=p.stream(s,'a.out'); m=float(st.C.min()); k=A.species[int(np.asarray(st.C).min(0).argmin())]; InfluentSeries(t=s.t,Q=st.Q,C=st.C,model=A); return 'accepted; smallest',k,m
say('2 own outlet as a feed',own)
def vol(**o):
    p=Plant('w',time_unit='d'); u=tank('a',100.); u.size_parameters=True; p.add_unit(u); p.add_influent('f',A.influent(dict(SI=100.),Q=100.),to='a.in'); return fit(p,{'a.volume':130.},['a.out'],**o)
say('3 volume in (0,1000)',lambda:vol(bounds={'a.volume':(0.,1000.)})); say('3 volume in (1,1000)',lambda:vol(bounds={'a.volume':(1.,1000.)}))
