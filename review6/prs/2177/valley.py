src=open("synth.py").read(); exec(src[:src.index("class Pr:")])
import jax,jax.numpy as jnp,collections
W=NS(span=100.,gap=.01); rng=np.random.default_rng(5)
F={"sum of squares, min 0":lambda x:jnp.sum((x-.3)**2),"sum of squares, min 1e-6":lambda x:1e-6+jnp.sum((x-.3)**2),"min 1":lambda x:1+jnp.sum((x-.3)**2),"valley 1e6 floor 1":lambda x:1e6*(x[1]-x[0]**2)**2+(1-x[0])**2+1.,"valley 1e3 floor 1":lambda x:1e3*(x[1]-x[0]**2)**2+(1-x[0])**2+1.,"A-like 1/x":lambda x:1/(x[0]*x[1]*(1-x[0])+1e-9)+1/(x[1]+1e-9)}
for n,f in F.items():
    g=jax.jit(jax.value_and_grad(f))
    for tol in (1e-9,1e-6):
        c=collections.Counter(); st=collections.Counter()
        for k in range(100):
            u=rng.uniform(0,1,2); p=lambda x:g(jnp.asarray(x)); r=[]
            for fn in (BASE,NEW): LOG.clear(); x,q=fn(p,u,False,1.,NS(time_slices=()),W,100,tol); r.append((float(p(x)[0]),q.success,q.status))
            d=(r[1][0]-r[0][0])/max(abs(r[0][0]),1e-30); c["better"]+=d<-1e-3; c["worse"]+=d>1e-3; c["T->F"]+=r[0][1] and not r[1][1]; c["T->F, value no better"]+=r[0][1] and not r[1][1] and d>-1e-3
            if r[0][1] and not r[1][1]: st[r[1][2],q.message]+=1
        print(f"{n:26s} tol {tol:g}",{a:b for a,b in c.items() if b},dict(st))
