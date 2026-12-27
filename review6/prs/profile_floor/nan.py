"""One or two failed points (NaN) in ordinary and walled profiles; mirror symmetry and invariance to units."""
from core import *; rng=np.random.default_rng(2); n_=w=wo=bet=nn=0; sym=0; w5=0; ex=[]
for _ in range(12000):
    wl=rng.random()<.5; q=10**rng.uniform(.7,3); L=rng.uniform(1,4); c0=rng.uniform(-.8,.8)
    f=(lambda u:1.92*(u/L)**2+np.maximum(u-.2,0)*q) if wl else (lambda u:1.92*u**2*np.exp(-c0*np.tanh(u/2)))
    (a,b),_y=true(f,-6,6,n=6001)
    if a is None or b is None: continue
    W=b-a; g=np.linspace(a-rng.uniform(.1,1)*W,b+rng.uniform(.1,1)*W,int(rng.integers(5,25))); y=f(g); y[rng.choice(len(g),rng.integers(0,3),replace=False)]=np.nan
    dl=y-np.nanmin(y); c={k:v[0](g,dl,1.92) for k,v in T.items()}
    m=T['branch'][0](-g[::-1],dl[::-1],1.92); u=T['branch'][0](g*1e6,dl,1.92); eq=lambda p,r:all((x is None)==(z is None) and (x is None or abs(x-z)<1e-6*W) for x,z in zip(p,r))
    sym+=not eq(c['branch'],tuple(None if x is None else -x for x in m[::-1])) ; sym+=not eq(c['branch'],tuple(None if x is None else x/1e6 for x in u))
    e={k:max([abs(x-z)/W for x,z in zip(v,(a,b)) if x is not None],default=0) for k,v in c.items()}; o={k:sum(x is None for x in v) for k,v in c.items()}
    n_+=1; nn+=o['branch']!=o['old']; w+=e['branch']>e['main']+.01; w5+=e['branch']>e['main']+.05; bet+=e['branch']<e['main']-.05; wo+=e['branch']>e['old']+(g[1]-g[0])/W
print('cases',n_,'branch worse than main >1%',w,'>5%',w5,'better >5%',bet,'worse than 0.6.0 by a cell',wo,'another number of open sides than 0.6.0',nn,'asymmetric or unit-dependent',sym)
