exec(open("2108/b/pre.py").read()); import resource
n=int(sys.argv[1]); I={"default":None,"dense":DEN,"col":COL}[sys.argv[2]]
p=tiny(n); q=p.default_parameters(); y0=p.initial_state(); i=p.parameter_index("simple_decay.A_to_B.k"); e=p._state_layout["late"][0]; kw={} if I is None else dict(integrator=I)
f=lambda x:p.solve((0.,40.),jnp.array([40.]),params=x,y0=y0,rtol=1e-8,**kw).state[-1,e]
pk=lambda:round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,2)
t=time.time(); a=float(jax.grad(f)(q)[i]); g=pk(); t1=time.time()-t; t=time.time(); h=float(jax.grad(lambda x:jax.grad(f)(x)[i])(q)[i]); print(TREE.split("/")[-1],sys.argv[2],"states",len(y0),"gradient",a,f"{t1:.0f}s peak {g} GB | grad(grad)",repr(h),f"{time.time()-t:.0f}s peak {pk()} GB",flush=True)
