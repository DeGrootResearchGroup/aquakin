# second derivative (reverse over reverse) through a plant of >= 50 states with the DEFAULT settings
exec(open("2108/b/pre.py").read())
p=tiny(26); q=p.default_parameters(); y0=p.initial_state(); i=p.parameter_index("simple_decay.A_to_B.k"); e=p._state_layout["late"][0]
print(TREE.split("/")[-1],"states",len(y0))
def f(x,**k): return p.solve((0.,40.),jnp.array([40.]),params=x,y0=y0,rtol=1e-8,**k).state[-1,e]
fd=lambda h:(float(f(q.at[i].add(h)))-2*float(f(q))+float(f(q.at[i].add(-h))))/h**2
gfd=lambda h:(float(jax.grad(f)(q.at[i].add(h))[i])-float(jax.grad(f)(q.at[i].add(-h))[i]))/2/h
k=float(q[i]); print("RIGHT (central difference of the gradient)",gfd(1e-3*k),gfd(1e-2*k),"(second difference of the solve)",fd(3e-2*k))
for tag,kw in (("default",{}),("dense",dict(integrator=DEN))):
    T("GOT jax.grad(jax.grad) "+tag,lambda:float(jax.grad(lambda x:jax.grad(lambda z:f(z,**kw))(x)[i])(q)[i]))


