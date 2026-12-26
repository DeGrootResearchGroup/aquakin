"""A stream saved with to_csv and fed to a second plant. RIGHT: the series read back equals the stream
(Q per plant clock, C in model units, T in K) at every saved time, for every clock/time_unit/units option."""
from tiny import *
from aquakin.plant import *
warnings.simplefilter('ignore')
asm1=aquakin.load_model('asm1'); adm1=aquakin.load_model('adm1')
import tempfile, itertools
d=tempfile.mkdtemp()
for m,comp in ((asm1,{'SS':60.,'XS':200.,'SNH':25.,'SALK':7.}),(adm1,{'S_su':1.,'X_pr':3.,'S_IN':.05,'S_IC':.05,'S_cat':.04})):
  for clock in ('d','h','min'):
    f={'d':1,'h':24,'min':1440}[clock]
    p=Plant('x',time_unit=clock); U=CSTRUnit('tank',m,volume=60.,input_port_names=['a'],conditions={'T':293.15}) if m is not adm1 else ADM1DigesterUnit('tank',m,volume=600.,input_port_names=['a'],conditions={'T':308.15})
    p.add_unit(U); 
    p.add_influent('a',InfluentSeries(t=jnp.asarray([0,.5,1.]),Q=jnp.asarray([100.,300,50]),C=jnp.stack([m.concentrations(comp,base='zero')*k for k in (1,2,1)]),model=m,T=jnp.asarray([285.,290,288])),to='tank.a')
    p.register_stream('eff',f'tank.{U.output_ports[0]}')
    for tu in (None,'h','d'):
        fac= f if tu is None else {'h':24,'d':1}[tu]
        s=p.solve((0,1.*fac),t_eval=jnp.linspace(0,1,6)*fac,time_unit=tu); st=s.stream('eff')
        for u in (None,'mg/L') if m is asm1 else (None,):
            if u: u={sp:'mg/L' for sp in ('SS','XS')} | {'SNH':'kg/m3' if 0 else 'mg/L'}
            fn=f'{d}/a.csv'
            try: st.to_csv(fn,units=u); r=read_influent_csv(fn,m)
            except Exception as e: print(m.name,clock,tu,u,'FAIL',str(e)[:200]); continue
            nat=1. if m.time_unit=='d' else None
            t=np.asarray(s.t)/fac; Q=np.asarray(st.Q)*f
            print(m.name,clock,tu,bool(u),'max rel err t,Q,C,T:',*(float(np.max(np.abs(np.asarray(a)-b)/(np.abs(b)+1e-30))) for a,b in ((r.t,t),(r.Q,Q),(r.C,np.asarray(st.C)),(r.T,np.asarray(st.T)))))
