import faulthandler,sys; faulthandler.dump_traceback_later(70,repeat=False)
from st2 import *
p=loop(); p.units['st'].output_flow_bias=5.; p.units['st'].level_gain=.5
v=p.default_parameters(); p.initial_state(); print(dict(zip(p.parameter_names(),np.asarray(v))),flush=True)
for r in(1e-6,1e-10):
    t=time.time(); 
    try: s=p.solve((0,1.7),jnp.array([1.7]),params=v,rtol=r,atol=1e-3*r*100,integrator=I(max_steps=30000)); print(r,s.state[-1],f'{time.time()-t:.0f}s',flush=True)
    except Exception as e: print(r,type(e).__name__,str(e)[:300],f'{time.time()-t:.0f}s',flush=True)
