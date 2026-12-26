from q7 import P
from lib import *
from q1 import full
print("=======q11")
m,_=load(full()); 
S=aquakin.SolverSettings(rtol=1e-9,atol=1e-10,integrator=aquakin.IntegratorConfig(dtmax=0.002),diff=aquakin.DifferentiationConfig(adjoint_max_steps=4000))
r=aquakin.BatchReactor(m,m.default_conditions(),settings=S)
w0=jnp.array([1.,2,3,4,5,6,7,8])
L=lambda p,C,T: jnp.vdot(w0,r.solve(C,params=p,conditions=aquakin.SpatialConditions({"T":T}),t_span=(0,.02)).C[-1])
p=m.default_parameters(); C=m.default_concentrations(); T=jnp.array([288.15])
g=jax.jit(jax.grad(L,argnums=(0,1,2)))(p,C,T)
Lj=jax.jit(L)
for a,x,names in ((0,p,m.parameters),(1,C,m.species),(2,T,["T"])):
    for i,n in enumerate(names):
        h=float(abs(x[i]))*1e-4 or 1e-4
        A=[p,C,T]; A[a]=x.at[i].add(h); u=Lj(*A); A[a]=x.at[i].add(-h); d=Lj(*A); fd=float(u-d)/(2*h)
        rel=abs(fd-float(g[a][i]))/(abs(fd)+1e-6)
        print(n,f"{fd:.8g} {float(g[a][i]):.8g} {rel:.1e}", "<<<<" if rel>1e-4 else ""); sys.stdout.flush()
