"""Failed solves still reported, inputs, jit and vmap, A2O and ozone; run on both trees and compare the lines."""
import sys,warnings; warnings.simplefilter("ignore"); sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/prs/2123")
import aquakin,jax,jax.numpy as jnp,numpy as np; from aquakin import *; import battery as Q
a=Q.a; I=IntegratorConfig
def tr(l,f):
    try: x=np.asarray(f()); print(l,x.dtype,x.shape,repr(float(np.abs(x).sum())),"nan",bool(np.isnan(x).any()),flush=True)
    except Exception as e: print(l,"RAISED",type(e).__name__,str(e)[:110].replace("\n"," "),flush=True)
co=a.default_conditions(); y=a.concentrations({"SO":2.,"SNH":20.,"SS":60.,"XB_H":2000.,"XS":100.,"SALK":7.}); B=lambda **k:BatchReactor(a,co,settings=SolverSettings(**k)); v=a.default_parameters()
tr("step budget",lambda:B(integrator=I(max_steps=5)).solve(y,(0,.5)).C); tr("nan parameter",lambda:B().solve(y,(0,.5),params=v.at[0].set(np.nan)).C); tr("nan start",lambda:B().solve(y.at[0].set(np.nan),(0,.5)).C); tr("inf start",lambda:B().solve(y.at[1].set(np.inf),(0,.5)).C)
tr("float32 start",lambda:B().solve(np.asarray(y,np.float32),(0,.5)).C); tr("integer start",lambda:B().solve(np.asarray(y).round().astype(int),(0,.5)).C); tr("all zero start",lambda:B().solve(jnp.zeros(len(a.species)),(0,.5)).C)
S=jnp.stack([y,y*0,y.at[4].set(0.)]); r=B(); f=lambda q:r.solve(q,(0,.3),jnp.array([.3])).C[-1]
tr("vmap with a zero member",lambda:jax.vmap(f)(S)); tr("  one by one",lambda:jnp.stack([f(q) for q in S])); tr("jit vmap grad",lambda:jax.jit(jax.vmap(jax.grad(lambda q:f(q).sum())))(S+1e-3)); tr("  one by one",lambda:jnp.stack([jax.grad(lambda q:f(q).sum())(q+1e-3) for q in S])); tr("vmap order5",lambda:jax.vmap(lambda q:B(integrator=I(order=5)).solve(q,(0,.3),jnp.array([.3])).C)(S))
m=aquakin.load_model_from_file('/tmp/claude-0/s/258095737608/scratchpad/pr/ez/tests/fixtures/simple_model.yaml'); t=TanksInSeries(m,SpatialConditions.uniform(1,T=293.15),30,20.); g=lambda k:t.solve(jnp.array([0.,0.]),(0,20.),jnp.array([20.]),params=jnp.array([k]),inlet={"A":1.}).C[-1]
tr("tanks vmap",lambda:jax.vmap(g)(jnp.array([.05,.1,.2]))); tr("  one by one",lambda:jnp.stack([g(k) for k in (.05,.1,.2)])); tr("tanks vmap grad",lambda:jax.vmap(jax.grad(lambda k:g(k).sum()*0+g(k)[1]))(jnp.array([.05,.1]))); tr("tanks nan",lambda:g(np.nan))
p=Q.line(Q.ser([0,60]),n=2); pv=p.default_parameters(); tr("plant nan parameter",lambda:p.solve((0,1.),params=pv.at[0].set(np.nan)).state); tr("plant fast nan",lambda:p.solve((0,1.),params=pv.at[0].set(np.nan),forward_fast=True).state); tr("plant fast",lambda:p.solve((0,1.),jnp.array([1.]),params=pv,forward_fast=True).state); tr("plant budget",lambda:p.solve((0,1.),integrator=I(max_steps=5)).state)
for n in ("ozone_bromate","uv_h2o2","wats_sewer","asm2d","asm3","chlorine_decay","adm1"):
    try: q=aquakin.load_model(n)
    except Exception as e: print("no model",n); continue
    tr(n,lambda:BatchReactor(q,q.default_conditions()).solve(q.default_concentrations(),(0,1.),jnp.linspace(.2,1,5)).C)
try:
    from aquakin.plant import build_a2o; w=build_a2o(); tr("a2o",lambda:w.solve((0,2.),jnp.array([1.,2.])).state)
except Exception as e: print("a2o",type(e).__name__,str(e)[:200])
