exec(open("2108/b/pre.py").read()); mode=sys.argv[1]
if mode=="broken": break_()
p=tiny(); q=p.default_parameters(); G=np.asarray(jax.grad(end(p))(q))
def t(tag,f): T(tag,lambda:f"relerr {err(f(),G):.1e}")
t("jax.checkpoint outside",lambda:jax.grad(jax.checkpoint(end(p)))(q))
t("jax.checkpoint warm plant, jit",lambda:jax.jit(jax.grad(jax.checkpoint(end(p))))(q))
t("pmap",lambda:jax.pmap(jax.grad(end(p)))(q[None])[0])
t("custom scan of grads",lambda:jax.jit(lambda b:jax.lax.scan(lambda c,x:(c,jax.grad(end(p))(x)),0,b)[1])(q[None])[0])
def hvp():
    try: return f"{np.asarray(jax.jvp(jax.grad(end(p)),(q,),(jnp.ones_like(q),))[1])}"
    except Exception as e: return f"{type(e).__name__} {str(e)[:200]}"
T("forward over reverse",hvp)
T("reverse over reverse",lambda:np.asarray(jax.grad(lambda x:jnp.sum(jax.grad(end(p))(x)**2))(q)))
