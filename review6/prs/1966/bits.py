exec(open("1966/pre.py").read()); import hashlib; te=jnp.linspace(0,1,5); h=lambda x:hashlib.sha1(np.asarray(x).tobytes()).hexdigest()[:14]
for nm,m in (("plain",plain),("set",bs())):
    p=b1(m); s=p.solve((0.,1.),te); q=p.default_parameters(); ev=p.evaluate(s); print(nm,"solve",h(s.state),"evaluate",hashlib.sha1(repr(ev.as_dict()).encode()).hexdigest()[:14],"steady",h(p.steady_state().state)); 
    if nm=="plain": print(" gradient",h(jax.grad(lambda x:jnp.sum(p.solve((0.,.2),jnp.array([.2]),params=x).state[-1]))(q)))
    L=[]
    for i in range(80): x=q*(1+1e-9*i); t=time.perf_counter(); jax.block_until_ready(p.solve((0.,.05),jnp.array([.05]),params=x).state); L.append(time.perf_counter()-t)
    print(" repeated solve median ms",round(1e3*float(np.median(L[5:])),2))
