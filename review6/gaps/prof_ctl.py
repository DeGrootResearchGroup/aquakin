"""Profile of k with the PI setpoint refitted (plant 'ctl'): the objective scanned over the setpoint."""
from gp import *
from aquakin.plant import plant_profile_likelihood
p=ctl(); d=np.genfromtxt('proj/ctl/studies/prof/data.csv',delimiter=',',names=True); ti=d['t']; obs=np.stack([d['effluentA'],d['effluentB']],1); K='decay2.r1.k'; X='pi.setpoint'; sg=np.array([.3,.5])
f=lambda k,x: .5*(((obs-np.asarray(p.stream(p.solve((0.,2.),jnp.asarray(ti),params=p.parameter_values({K:float(k),X:float(x)}),rtol=1e-8),'effluent').C)[:,:2])/sg)**2).sum()
g=[4.2,6,8,9,10,11,12,13,14,14.5,15,16,17,18,20,25,30,35]
for k in (2.7,2.9,3.0): print(k,[(x,round(f(k,x),2)) for x in g])
gr=np.linspace(2.7,3.3,7)
r=plant_profile_likelihood(p,obs,ti,[K,X],grid=gr,profile_param=K,observables=[('effluent',['A','B'])],params=p.parameter_values({X:14.}),sigma=jnp.asarray(sg)); print('profile',np.round(r.delta_loss,3),r.ci); print([k for k in dir(r) if k[0]!='_']); print(getattr(r,'params',None) if getattr(r,'params',None) is None else np.asarray(r.params)[:, [p.parameter_index(X)]].ravel())
