exec(open("2108/b/pre.py").read()); import resource
pk=lambda:round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,2)
p=tiny(26); q=p.default_parameters(); f=end(p,None); s=[]
for i in range(4): t=time.time(); jax.block_until_ready(jax.grad(f)(q)); s.append((round(time.time()-t,1),pk()))
print(TREE.split("/")[-1],"plain (not jitted) gradient, 55 states, default: (seconds, peak GB) of 4 calls",s)
