"""BSM2 with reject storage: the tank (160 m3) made to fill, 0.6 d from its built start. Values and derivatives by the tank's volume, its release and a feed constant. RIGHT: central differences at rtol 1e-9; the tank's level also by a water balance of its saved streams."""
import warnings; warnings.simplefilter('ignore')
import sys,time,resource,numpy as np,jax,jax.numpy as jnp,aquakin; from aquakin import *; from aquakin.plant import *; import aquakin.plant.bsm as B, aquakin.plant.bsm.bsm2 as b2
TREE=aquakin.__file__.split('/')[-3]; kw=eval(sys.argv[1]) if len(sys.argv)>1 else {}
a,d=B.bsm2_asm1_model(),aquakin.load_model('adm1'); p=b2.build_bsm2(asm1_model=a,adm1_model=d,reject=b2.RejectStorage(**kw)); p.add_influent('feed',B.bsm2_constant_influent(a))
s=[n for n,u in p.units.items() if isinstance(u,StorageTank)][0]; u=p.units[s]; print(TREE,s,u.volume,u.output_flow,u.level_setpoint,u.initial_fraction); u.size_parameters=True
v=p.default_parameters(); y=p.initial_state(); w=B.bsm2_warm_start(p); y=jnp.asarray(w) if w.shape==y.shape else y; o,n=p._state_layout[s]; iv=o+n-1; ih=o+a.species_index['SNH']; it=p._state_layout['tank5'][0]+a.species_index['SNH']; ix=jnp.array([iv,ih,it]); T=.6
y=y.at[iv].set(.85*u.volume)
F=lambda q,r=1e-7,**k:p.solve((0.,T),jnp.array([T]),params=q,y0=y,rtol=r,atol=1e-2*r*1e2,**k).state[-1,ix]
t=time.time(); J=np.asarray(jax.jacrev(F)(v)); print(TREE,'reverse',f'{time.time()-t:.0f}s','peak',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,'MB',flush=True)
