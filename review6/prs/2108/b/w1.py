exec(open("2108/b/pre.py").read()); break_()
p=tiny(); q=p.default_parameters(); d=tiny(); G=jax.grad(end(d,DEN))(q)
def rep(tag,mk,want):
    def f():
        r,w,n=rec(mk)
        if isinstance(r,Exception): return f"RAISED {type(r).__name__} {str(r)[:200]}"
        return f"relerr {err(r,want):.1e} warnings (returned,ready,barrier) {n} {[x[70:200] for x in w[:3]]}"
    T(tag,f)
print("states",p._total_state_size)
g=jax.grad(end(p)); rep("grad 1",lambda:g(q),G); rep("grad 2",lambda:g(q),G); rep("grad 3 (no block)",lambda:g(1.0*q),G)
rep("value_and_grad",lambda:jax.value_and_grad(end(p))(q)[1],G)
many=lambda s,e:s.state[:,e:e+2].ravel(); Jd=jax.jacrev(end(d,DEN,many))(q); rep("jacrev 4 outputs",lambda:jax.jacrev(end(p,COL,many))(q),Jd)
j=jax.jit(g); [rep(f"jit call {i}",lambda:j(q),G) for i in (1,2,3)]
off=q.at[p.parameter_index("pump.on")].set(0.) if "pump.on" in p.parameter_names else None
print([n for n in p.parameter_names])
B=jnp.stack([q,1.1*q,.9*q]); BD=jnp.stack([jax.grad(end(d,DEN))(x) for x in B]); v=jax.jit(jax.vmap(g)); rep("vmap 1",lambda:v(B),BD); rep("vmap 2",lambda:v(B),BD)
rep("lax.map",lambda:jax.jit(lambda b:jax.lax.map(g,b))(B),BD)
rep("scan",lambda:jax.jit(lambda b:jax.lax.scan(lambda c,x:(c,g(x)),0,b)[1])(B),BD)
rep("pmap",lambda:jax.pmap(g)(B[:1]),BD[:1])
rep("two solves in one loss",lambda:jax.grad(lambda x:end(p)(x)+end(p)(1.1*x))(q),jax.grad(lambda x:end(d,DEN)(x)+end(d,DEN)(1.1*x))(q))
rep("remat",lambda:jax.grad(jax.checkpoint(end(p)))(q),G)
for flt in("error","ignore","default","once"):
    def f():
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter(flt)
            out=[]
            for k in range(2):
                try: r=jax.grad(end(p))(q); jax.block_until_ready(r); jax.effects_barrier(); out.append(f"relerr {err(r,G):.1e}")
                except BaseException as e: out.append(f"{type(e).__name__}: {str(e)[:160]!r} ... {str(e)[-160:]!r}")
        return out,len(pat(w))
    T("filter "+flt,f)
rep("after error, again",lambda:g(q),G)
def th():
    o={}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); ts=[threading.Thread(target=lambda i=i:o.__setitem__(i,np.asarray(j(q)))) for i in range(3)]; [t.start() for t in ts]; [t.join() for t in ts]; n=len(pat(w)); jax.effects_barrier()
    return n,len(pat(w)),[err(x,G) for x in o.values()]
T("3 threads",th)
