"""The tank's volume as a design variable, from just too small to just large enough: the level (30 m3, feed 100(1+.3 sin 2 pi t), outflow 100) peaks at 39.549 m3 at t=.5, so full (.9 V) is reached for V < 43.943 and the 1 % band below it for V < 44.387.
RIGHT: my own scipy solve, one-sided and central differences."""
from day import *
T=.8; p=base(V=60.,amp=.3,f0=.5); q=p.default_parameters(); y=p.initial_state(); iA=m.species_index['A']; ls=p._state_layout; a,b=ls['st'][0],ls['down'][0]; C0=(float(y[a+iA]),float(y[b+iA])); ix=jnp.array([a+m.n_species,a+iA,b+iA]); 
F=lambda z,r=1e-7,**kw:p.solve((0.,T),jnp.array([T]),params=z,rtol=r,atol=1e-1*r,**kw).state[-1,ix]
O=lambda **kw:np.array(own(**{**dict(out=100.,amp=.3,q0=100.),**kw},x0V=30.,C0=C0,k=.1,T=T)[:3]); i=p.parameter_index('st.volume'); j=p.parameter_index('st.output_flow')
G=jax.jit(F) if False else F
for V in(40.,43.,43.8,43.94,43.95,44.1,44.3,44.38,44.39,44.5,46.):
    z=q.at[i].set(V); f0=O(V=V); h=2e-3; up=(O(V=V+h)-f0)/h; dn=(f0-O(V=V-h))/h; g=np.asarray(jax.jacrev(lambda v:F(z.at[i].set(v)))(z[i])); fw=np.asarray(jax.jacfwd(lambda v:F(z.at[i].set(v),diff=ROUTES[2][1]))(z[i]))
    print(f'{TREE} V {V}: value plant-own {np.abs(np.asarray(F(z))-f0).max():.1e} | d/dV RIGHT below {np.round(dn,4)} above {np.round(up,4)} | reverse {np.round(g,4)} forward {np.round(fw,4)}',flush=True)
