from m1 import *
import re
W='/tmp/claude-0/s/454775769116/scratchpad/i/work/'
def pl(m,feed,V=100.,Q=100.,init=None,recycle=False):
    p=Plant('s',time_unit='d'); p.add_unit(CSTRUnit('tank',m,V,['in'],conditions={'T':308.15,'pH':7.8}))
    p.add_unit(CSTRUnit('post',m,V,['in'],conditions={'T':308.15,'pH':7.8}))
    p.add_influent('feed',InfluentSeries.constant(m,Q=Q,**feed),to='tank.in'); p.connect('tank','post.in'); return p
def go(m,label,feed,y0=None,V=100.,pH=7.8,**k):
    p=pl(m,feed,V=V); 
    for u in p.units.values(): u.conditions['pH']=pH
    for h in ('steady','solve'):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            try:
                z=np.asarray(p.initial_state()).copy()
                idx=[i for u in ('tank','post') for i,s in enumerate(m.species) if s.startswith('X_')]
                for n,u in enumerate(('tank','post')):
                    st=p._state_layout[u][0]
                    for i,s in enumerate(m.species):
                        if s.startswith('X_') and (y0 is None or s in y0): z[st+i]=0.
                if h=='steady': y=p.steady_state(y0=jnp.asarray(z)).state
                else: y=p.solve(t_span=(0,60.),t_eval=jnp.asarray([0.,20,60]),y0=jnp.asarray(z)).state[-1]
                out={u:{s:round(float(v),4) for s,v in zip(m.species,p._split_state(jnp.asarray(y))[u])} for u in ('tank','post')}
            except Exception as e: out=(type(e).__name__,str(e)[:300])
        print(label,h,out); print('    WARN',[(x.category.__name__,str(x.message)[:330]) for x in w])
m=aquakin.load_model('precipitation_struvite_calcite')
F=dict(S_Mg=5.2,S_NH=70.,S_PO4=3.1,S_Ca=2.7,S_IC=72.)
def hand():
    C=m.concentrations(dict(F,X_struvite=1e-3,X_calcite=1e-3)); cond={'T':jnp.array([308.15]),'pH':jnp.array([7.8])}
    r=np.asarray(m.rates(C,m.default_parameters(),cond,0)); print(dict(zip(m.reaction_names,r/1e-3)),'minus D=1/d')
def noseed(): go(m,'noseed',F)
def only_struv(): go(m,'no struvite, calcite seeded',F,y0=('X_struvite',))
def low(): go(m,'undersat pH6',F,pH=6.0)
def fast(): go(m,'HRT 0.02 d',F,V=2.)
def grams():
    t=open('/home/user/aquakin/aquakin/models/precipitation_struvite_calcite.yaml').read()
    # struvite solid in g/m3? conversion refused or right
    t=t.replace('name: precipitation_struvite_calcite','name: g').replace('{name: X_struvite, default_concentration: 1.0e-3, units: "mol/m3"','{name: X_struvite, default_concentration: 0.245, units: "g/m3"'); open(W+'g.yaml','w').write(t); mg=aquakin.load_model_from_file(W+'g.yaml')
    go(mg,'struvite in g/m3',F)
for f in (hand,noseed,only_struv,low,fast,grams): T(f)
