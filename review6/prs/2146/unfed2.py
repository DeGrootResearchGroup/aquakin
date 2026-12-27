"""A storage tank with no inflow and a release of 40 m3/d, 45 m3 default full. steady_state against a long run."""
import warnings
import aquakin,jax.numpy as jnp,os
from aquakin.plant import *
A=aquakin.load_model('asm1')
for q in (0.,.01,1.,20.):
    p=Plant('w',time_unit='d'); p.add_unit(CSTRUnit('a',A,volume=100.,input_port_names=['in'],conditions={'T':293.15})); p.add_unit(SetpointSplitter('s',A,{'side':q},'main')) 
    print(inspect.signature(SetpointSplitter)) if False else None
    p.add_unit(StorageTank('st',A,volume=50.,output_flow=40.)); p.connect('a','s'); p.connect('s.side','st'); p.add_influent('f',A.influent(dict(SI=30.),Q=100.),to='a.in')
    p.initial_state(); o,n=p._state_layout['st']; iv=o+n-1
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        r=p.steady_state(); print(os.environ['TREE'],'feed',q,'steady V',float(r.state[iv]),'converged',bool(r.converged),[str(x.message)[:160] for x in w])
    print('long run V',float(p.solve((0.,400.),t_eval=jnp.array([0.,400.])).state[-1,iv]))
