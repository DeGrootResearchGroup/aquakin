from common import *
import aquakin.integrate.reused_jacobian as rj
o=rj.ReusedJacobianKvaerno3.step; HIT=[0]
def st(self,*a,**k): HIT[0]+=1; return o(self,*a,**k)
rj.ReusedJacobianKvaerno3.step=st
m=load_model("asm1"); c=m.default_conditions(); p=m.default_parameters(); C=m.default_concentrations(); T=(0.,1.); t=jnp.asarray([.5,1.])
def S(low,reuse=True,md="reverse",me="stable"): return SolverSettings(integrator=IC(reuse),diff=DifferentiationConfig(mode=md,method=me,adjoint_low_memory=low))
f=lambda r:lambda q:jnp.sum(r.solve(C,T,t,params=q).C**2)
gd=jax.grad(f(BatchReactor(m,c,settings=S(False,False))))(p)
for lab,s in(("reuse",S(False)),("reuse + low memory",S(True)),("low memory, no reuse",S(True,False)),("reuse through_solve reverse",S(False,True,"reverse","through_solve")),("reuse forward",S(False,True,"forward","through_solve"))):
    HIT[0]=0; STEPS.clear()
    try:
        r=BatchReactor(m,c,settings=s); g=(jax.grad if "forward" not in lab else jax.jacfwd)(f(r))(p); jax.effects_barrier(); print(lab,"reuse traced",HIT[0],"steps",STEPS[:2],"rel diff to default grad",float(jnp.linalg.norm(g-gd)/jnp.linalg.norm(gd)),flush=True)
    except Exception as e: print(lab,type(e).__name__,str(e)[:200],flush=True)
