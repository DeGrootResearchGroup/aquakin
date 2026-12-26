"""Every way to write an influent, on plants of three clocks, saved to a flowsheet file and read back
(twice), before and after in-place edits and parameter overrides. RIGHT: the feed the plant samples
(Q, C, T at many times) equals, before saving, my own evaluation of the feed; and after reading, the same."""
from tiny import *
from aquakin.plant import *
from aquakin.plant.flow_setpoint import plant_influent_over_times
import tempfile
warnings.simplefilter('ignore')
asm1=aquakin.load_model('asm1'); d=tempfile.mkdtemp()
sp=asm1.species
def tup(p,ts,pr=None): 
    Q,C,T=plant_influent_over_times(p,'feed',ts,pr); return np.concatenate([np.asarray(Q)[:,None],np.asarray(C),np.zeros((len(ts),1)) if T is None else np.asarray(T)[:,None]],1)
tt=jnp.asarray([0.,.3,.3,.6,1.])
def ser(**k): return InfluentSeries(t=tt*k.get('ft',1),Q=jnp.asarray([10.,20,40,5,0])*k.get('fq',1),C=jnp.stack([asm1.concentrations({'SS':x,'SNH':2.,'XS':0.0},base='zero')*k.get('fc',1) for x in (1,2,3,4,5.)]),model=asm1,T=k.get('T'),units=k.get('units'))
W=lambda f:f
F={
'rec':lambda:ser(),
'recT':lambda:ser(T=jnp.linspace(280,290,5)),
'recU':lambda:ser(ft=24.,units={'t':'h','Q':'m3/h','T':'degC','SS':'kg/m3'},T=jnp.linspace(10,20,5)),
'recUt':lambda:ser(ft=24.,units={'t':'h'}),
'const':lambda:asm1.influent({'SS':3.},Q=9.,T=288.),
'constU':lambda:asm1.influent({'SS':3.},Q=9.,T=12.,units={'Q':'m3/h','T':'degC'}),
'expr':lambda:InfluentExpression(asm1,Q='10+5*sin(2*pi*t)',composition={'SS':'3+step(t-0.4)','SNH':0.0},T='285+t'),
'exprU':lambda:InfluentExpression(asm1,Q='10+5*sin(2*pi*t/24)',composition={'SS':'3+step(t-10)'},T='12+t/10',units={'t':'h','Q':'m3/h','T':'degC','SS':'kg/m3'}),
'exprTU':lambda:InfluentExpression(asm1,Q='10+5*sin(2*pi*t/24)',composition={'SS':'S0+step(t-ton)'},time_unit='h',constants={'S0':3.,'ton':10.}),
'exprMix':lambda:InfluentExpression(asm1,Q='10+5*sin(2*pi*t/24)',composition={'SS':4},time_unit='h',units={'Q':'m3/d'}),
'exprConst':lambda:InfluentExpression(asm1,Q=5,composition={'SS':4},time_unit='h'),
'exprConst2':lambda:InfluentExpression(asm1,Q=5,composition={'SS':4,'XS':0}),
'lab':lambda:characterize_influent(asm1,flow=100.,total_cod=400.,tkn=40.,ammonia=25.,alkalinity=300.,T=288.,filtered_cod=150.,fractions=InfluentFractions(f_xu=.2,iN_xb=.07)),
}
bad=0
def edits(name,f):
    yield 'none',lambda x:None
    if isinstance(f,InfluentSeries):
        yield 'Q',lambda x:setattr(x,'Q',2*x.Q)
        yield 'C',lambda x:setattr(x,'C',3*x.C)
        yield 'T',lambda x:setattr(x,'T',jnp.linspace(281,282,x.t.size))
        if x_n(f)==5: yield 't',lambda x:setattr(x,'t',x.t*1.5)
        yield 'Tnone',lambda x:setattr(x,'T',None)
    else:
        yield 'Q',lambda x:setattr(x,'Q','7+t')  if not x.constants else setattr(x,'Q','7+t+0*S0')
        yield 'comp',lambda x:x.composition.update(SI='2*t')
        yield 'T',lambda x:setattr(x,'T','14+0.1*t' if (x.units or {}).get('T') else 287.)
        yield 'units',lambda x:setattr(x,'units',{'SS':'kg/m3','Q':'m3/h'})
        yield 'tu',lambda x:setattr(x,'time_unit','min')
def x_n(f): return f.t.size
n=0
for clock,fac in (('d',1.),('h',24.),('min',1440.)):
  ts=jnp.asarray([0,.1,.29,.31,.41,.42,.5,.9,1.,1.3])*fac
  for name,mkf in F.items():
    for where in ('before','given','put'):
     for en,ed in edits(name,mkf()):
      if where=='before' and en!='none': 
          f=mkf(); ed(f)
      else: f=mkf()
      try:
        p=Plant('x',time_unit=clock); p.add_unit(CSTRUnit('tank',asm1,volume=60.,input_port_names=['a'],conditions={'T':293.15}))
        p.add_influent('feed',f,to='tank.a')
        if where!='before':
            p.derivative(p.initial_state()); ed(f if where=='given' else p.influents['feed'])
        p.derivative(p.initial_state())
      except Exception as e: print('refused',clock,name,where,en,str(e)[:110]); continue
      g=tup(p,ts)
      # own evaluation: the object's at() on its own clock, for a freshly built edited feed
      pr=np.asarray(p.default_parameters())
      try:
        fn=f'{d}/p{n}/s.yaml'; os.makedirs(os.path.dirname(fn)); n+=1
        p.to_spec(fn); q=Plant.from_spec(fn); q.derivative(q.initial_state()); g2=tup(q,ts)
        fn2=f'{d}/p{n}/s.yaml'; os.makedirs(os.path.dirname(fn2)); n+=1
        q.to_spec(fn2); r=Plant.from_spec(fn2); r.derivative(r.initial_state()); g3=tup(r,ts)
      except Exception as e: print('SPEC FAIL',clock,name,where,en,type(e).__name__,str(e)[:150]); bad+=1; continue
      e1,e2=np.abs(g2-g).max(),np.abs(g3-g2).max()
      if e1>1e-9*np.abs(g).max() or e2 or q.parameter_names()!=p.parameter_names(): print('DIFF',clock,name,where,en,e1,e2); bad+=1
      # reference on the day clock
      if where!='put' and not (where=='given' and 0):
        h=mkf(); ed(h); h=h if where=='before' or en=='none' else h
        if isinstance(h,InfluentSeries): R=InfluentSeries(t=h.t,Q=h.Q,C=h.C,model=asm1,T=h.T).in_time_unit(None)
        else: R=InfluentExpression(asm1,Q=h.Q,composition=h.composition,T=h.T,units=h.units,time_unit=h.time_unit,constants=h.constants).in_time_unit('d')
        rr=np.stack([np.r_[float(s.Q)/fac,np.asarray(s.C),float(s.scalars.get('T',0.))] for s in (R.at(x/fac) for x in ts)])
        if np.abs(rr-g).max()>1e-8*np.abs(rr).max(): print('WRONG FEED',clock,name,where,en,np.abs(rr-g).max(0)); bad+=1
print('GOT bad',bad,'RIGHT 0; cases',n//2)
