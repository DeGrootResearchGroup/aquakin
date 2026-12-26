"""4-layer asm1 IFAS with a DO loop: steady state with each version's own default film seed and with a given seed.
RIGHT: a long dynamic solve from the same start (residual of dy/dt), and the two versions agreeing once the film seed is given."""
import sys,os,time,warnings; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *
print(aquakin.__file__); m=mod('asm1'); x=m.species_index; part=[s for s in m.species if s[0]=='X']; d=np.asarray(m.default_concentrations())
def seed(k):
    s=d.copy(); 
    for n in part: s[x[n]]*=k
    return jnp.asarray(s)
cod=[n for n in part if n!='XND']; kd=1e4/sum(d[x[n]] for n in cod); print('density factor',kd)
def build(init,aer,n=4):
    p=aquakin.Plant('p',time_unit='d'); p.add_unit(IFASUnit('tank',m,volume=1000.,input_port_names=['in'],specific_surface_area=500.,fill_fraction=.4,biofilm_thickness=5e-4,n_layers=n,conditions={'T':293.15},aeration=aer,**({} if init is None else dict(biofilm_initial=init))))
    p.add_influent('f',m.influent({'SI':30.,'SS':69.5,'XS':202.,'XB_H':28.,'SNH':31.,'SALK':7.},Q=2000.),to='tank.in'); return p
if __name__=="__main__":
  for lab,init in (('default',None),('thin (0.6.0 seed)',seed(1.)),('dense (1e4 gCOD/m3)',seed(kd))):
      for al,a in (('DO loop',aquakin.Aeration(do_setpoint=2.)),('kLa 100',aquakin.Aeration(kla=100.))):
          p=build(init,a); t=time.time()
          with warnings.catch_warnings(record=True) as W:
              warnings.simplefilter('always')
              try: r=p.steady_state()
              except Exception as e: print(lab,al,'EXC',repr(e)[:200]); continue
          b=np.asarray(p.states_by_unit(r.state)['tank']).ravel(); sg=p.signals_at(0.,r.state)
          print(lab,'|',al,'conv',bool(r.converged),r.method,r.iterations,'res',float(r.residual),'SS %.4f SNH %.4f SO %.4f SALK %.4f SNO %.4f'%tuple(b[x[n]] for n in('SS','SNH','SO','SALK','SNO')),{k:float(v) for k,v in sg.items()},[str(w.message)[:150] for w in W if 'aquakin' in str(w.category) or 'converge' in str(w.message)],round(time.time()-t),flush=True)
          dy=np.asarray(p.derivative(r.state)); j=np.argsort(-np.abs(dy))[:4]; nm=[u+'.'+n for u,e in p.state_names().items() for n in e]
          if not r.converged: print('   largest dy',[(nm[i],float(dy[i]),float(r.state[i])) for i in j])
