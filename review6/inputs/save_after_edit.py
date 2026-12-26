"""Save a solution after its plant was edited, with an event dose, parameters overridden, influents replaced; read it back in a FRESH
process. RIGHT: the live solution's streams / states read before the edit; statistics by my own trapezoid."""
import sys
from tiny import *
from aquakin.plant import *
warnings.simplefilter('ignore')
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),'saved_x'); import shutil
if len(sys.argv)<2:
    shutil.rmtree(out,ignore_errors=True)
    p=Plant('x',time_unit='h'); p.add_unit(CSTRUnit('tank',model,volume=60.,input_port_names=['a','b'],conditions={'T':293.15},size_parameters=True))
    t=np.array([0,.1,.1,.4,1.]); 
    p.add_influent('a',InfluentSeries(t=jnp.asarray(t),Q=jnp.asarray([100,100,500,500,0.]),C=jnp.asarray(np.c_[[10,10,80,20,20.],np.ones(5)]),model=model,T=jnp.linspace(285,295,5)),to='tank.a')
    p.add_influent('b',InfluentExpression(model,Q='q*(1+0.5*sin(2*pi*t))',composition={'A':'7+t'},T=280.,constants={'q':40.}),to='tank.b')
    ov={'b.q':55.,'tank.volume':44.,'a.T_offset':2.,'decay2.r1.k':3.}
    te=np.array([0,1.,2.4,2.4+1e-9,5,9.6,12.,12.5,24.])
    from aquakin.integrate.events import Event
    s=p.solve((0,24.),t_eval=jnp.asarray(te),params=p.parameter_values(ov),events=[Event.state_jump(at_times=[12.],unit='tank',add={'A':30.})] if hasattr(Event,'state_jump') else None,rtol=1e-8)
    z=s.stream('tank.out'); np.savez(out+'.npz',t=np.asarray(s.t),z=np.c_[np.asarray(z.Q),np.asarray(z.C),np.asarray(z.T)],st=np.asarray(s.state))
    p.units['tank'].volume=1000.; p.influents['a'].Q=p.influents['a'].Q*9; p.add_unit(MixerUnit('m2',['in'],model)); p.connect('tank','m2')
    p.influents['b'].Q=1.0+0 if 0 else 'q*3'
    s.save(out,streams=['tank.out']); print('events',s.events_log)
    z2=s.stream('tank.out'); print('live after edit unchanged',np.abs(np.asarray(z2.C)-np.asarray(z.C)).max())
    os.execv(sys.executable,[sys.executable,__file__,'read'])
r=aquakin.load_results(out); L=np.load(out+'.npz'); q=r.read('streams'); c=q['columns']; print(r.tables,q['time_unit'],q['units'])
print('stream diff',np.abs(np.c_[c['tank.out.Q'],c['tank.out.A'],c['tank.out.B'],np.array(c['tank.out.T'])+273.15]-L['z']).max(),'state diff',np.abs(np.array(list(r.read('states/tank')['columns'].values())).T-L['st']).max())
tt=np.array(q['t']); print('feed a.Q GOT',c['a.Q'],'RIGHT',(np.interp(tt/24,[0,.1,.1,.4,1.],[100,100,500,500,0.])/24).tolist()); print('b.Q GOT',c['b.Q'],'RIGHT',(55*(1+.5*np.sin(2*np.pi*tt/24))/24).tolist()); print('a.T',c['a.T'][:3],'RIGHT',np.interp(tt/24,[0,.1,.1,.4,1.],np.linspace(285,295,5))[:3]+2-273.15)
print({k:r.parameters[k] for k in ('b.q','tank.volume','a.T_offset','decay2.r1.k')})
