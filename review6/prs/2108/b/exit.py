exec(open("2108/b/pre.py").read()); break_(); p=tiny(); q=p.default_parameters(); g=jax.jit(jax.grad(end(p))); m=sys.argv[1]
if m=="unused": g(q)
if m=="used": print(float(g(q)[0]))
if m=="error": warnings.simplefilter("error"); print(np.asarray(g(q))[:2])
if m=="plain2": g(q); g(q); g(1.01*q)
print("end of script")
