"""Level-controlled tank in a recycle loop that fills: does the solve finish, in how many steps, and is it right? RIGHT: own scipy solve (water of the storage tank: feed 40+20 sin 2 pi t, release clip(5+.5(V-30)))."""
import diffrax; _o=diffrax.diffeqsolve; ST=[]
def _w(*a,**k):
    s=_o(*a,**k); jax.debug.callback(lambda n,r: ST.append((int(n),int(r))),s.stats['num_steps'],s.stats['num_rejected_steps']); return s
diffrax.diffeqsolve=_w
from st2 import *
from scipy.integrate import solve_ivp
def rhs(t,y):
    V=y[0]; Q=40+20*np.sin(2*np.pi*t); r=max(5+.5*(V-30),0); s=Q-(5+.5*(45-30)); room=min((45-V)/.5,1.) if s>0 else 1.; return [room*(Q-r) if room>0 else room*s]
for T in(.5,1.,1.7):
    p=loop(); p.units['st'].output_flow_bias=5.; p.units['st'].level_gain=.5; iV=p.initial_state() is not None and p._state_layout['st'][0]+m.n_species
    own=solve_ivp(rhs,(0,T),[25.],method='LSODA',rtol=1e-11,atol=1e-12,max_step=.01).y[0,-1]
    for r in(1e-6,1e-10):
        t=time.time()
        try: s=p.solve((0.,T),jnp.array([T]),rtol=r,atol=1e-1*r,integrator=I(max_steps=20000)); print(TREE,'T',T,'rtol',r,'V',float(s.state[-1,iV]),'own',own,'steps (all, rejected)',ST[-1:],f'{time.time()-t:.0f}s',flush=True)
        except Exception as e: print(TREE,'T',T,'rtol',r,type(e).__name__,str(e)[:250],ST[-1:],f'{time.time()-t:.0f}s',flush=True)
