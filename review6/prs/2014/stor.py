"""storage_report's overflow and shortfall (m3) of the small storage-fed SBR over 10 cycles (270 s) against my own fine water balance (fixed 1 ms steps), by how often the run is saved."""
import warnings; warnings.simplefilter('ignore')
import sys,os; TREE=os.environ['TREE']; sys.path.insert(0,os.environ['ROOT'])
import numpy as np,jax.numpy as jnp,aquakin
from tests import conftest as c
from aquakin.plant import storage_report
m=c.sbr_model.__wrapped__() if hasattr(c.sbr_model,'__wrapped__') else c.sbr_model.__pytest_wrapped__.obj()
f=c.make_small_sbr_plant; make=(f.__wrapped__ if hasattr(f,'__wrapped__') else f.__pytest_wrapped__.obj)(m)
T=270.
def own(Qf,V0,cap=60.,fd=10.,band=.01,dt=1e-3):
    n=int(T/dt); V=V0; ov=sh=0.; b=band*cap
    ts=(np.arange(n)+.5)*dt; Q=Qf(ts); D=np.where(np.mod(ts,27.)<5.,fd,0.)
    for q,d in zip(Q,D):
        w=min(max((V-b)/b,0),1); dr=w*d+(1-w)*min(q,d); fu=min(max((V-(cap-b))/b,0),1); o=fu*max(q-dr,0); V+=dt*(q-dr-o); ov+=o*dt; sh+=(d-dr)*dt
    return ov,sh
import aquakin.plant.sbr as sb; B=sb.STORAGE_BAND
cases={'fast swing, little overflow':("1.9*(1+0.5*cos(2*pi*t/11))",lambda t:1.9*(1+.5*np.cos(2*np.pi*t/11)),.7),'storm':("1.5+4*step(t-100)-4*step(t-130)",lambda t:1.5+4*((t>=100)&(t<130)),.5)}
for nm,(e,q,f0) in cases.items():
    ov,sh=own(q,f0*60.,band=B); out=[]
    for n in (11,28,55,271,1081):
        try: p=make('storage',Q=e,storage_initial_fraction=f0); s=p.solve(t_span=(0.,T),t_eval=jnp.linspace(0.,T,n),rtol=1e-6,atol=1e-8); r=storage_report(p,s,'sbr')
        except Exception as x: out.append(f'{n}: {type(x).__name__}'); continue
        out.append(f"{n}: {r.overflow_volume:.3f}/{r.shortfall_volume:.3f}"+('*' if getattr(r,'notes',()) else ''))
    print(TREE,nm,'RIGHT',f'{ov:.3f}/{sh:.3f}','| saves:',' '.join(out),flush=True)
