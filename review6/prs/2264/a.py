import warnings; warnings.simplefilter("ignore")
import aquakin,jax,jax.numpy as jnp,numpy as np,dataclasses,time
from aquakin.plant import *; from aquakin.plant.bsm import *
warnings.simplefilter("ignore")
a1=bsm2_asm1_model(); ad=aquakin.load_model("adm1")
def b2(T=None,Top=None,how="cond"):
  p=build_bsm2(a1,ad,do_control=False); p.add_influent("feed",bsm2_constant_influent(a1)); dg=[u for u in p.units if isinstance(p.units[u],ADM1DigesterUnit)][0]
  if Top: 
    for c in p.connections:
      if hasattr(c.translator,"T_op"): c.translator.T_op=Top
  if T and how=="cond": p.units[dg].conditions["T"]=T
  return p,dg
p,dg=b2(); y=bsm2_warm_start(p); q=p._coerce_params(bsm2_parameters(a1,ad)); print("sizes",bsm2_parameters(a1,ad).size,q.size,p.parameter_index(dg+".T")); out=p.derivative(y,params=q); np.save(f"2264/d35_{'new' if 'p2264' in aquakin.__file__ else 'base'}.npy",np.asarray(out)); print("digester",dg,[type(c.translator).__name__ for c in p.connections if c.translator is not None and "Id" not in type(c.translator).__name__])
iT=p.parameter_index(dg+".T"); iv=p.named_state(jnp.arange(y.size,dtype=float))
key=[(k,s.model.name) for k,s in p.outputs_at(0.,y,q).items() if False]
def alk(p,y,q):
  # what leaves the interface: take the inputs collected at each unit with a translator in
  o=p._collect_inputs if 0 else None
  return None
tr=[c for c in p.connections if c.translator is not None]
def through(p,y,q):
  r=[]
  import aquakin.plant.interfaces as I
  got={}
  for cls in (I.ADM1toASM1,I.ASM1toADM1):
    old=cls.translate_with_parameters
    def f(self,*a,_o=old,_n=cls.__name__,**k): v=_o(self,*a,**k); got[_n]=(v,k.get("digester_pH")); return v
    cls.translate_with_parameters=f; got[cls.__name__+"_o"]=old
  try: p.outputs_at(0.,y,q); p.derivative(y,params=q)
  finally:
    for cls in (I.ADM1toASM1,I.ASM1toADM1): cls.translate_with_parameters=got[cls.__name__+"_o"]
  v,h=got["ADM1toASM1"]; w,g=got["ASM1toADM1"]; C=lambda v:np.asarray(v.C if hasattr(v,"C") else v)
  return float(C(v)[a1.species_index["SALK"]]),float(h),float(C(w)[ad.species_index["S_IC"]]),float(g)
with jax.disable_jit():
  for T in (293.15,308.15,310.15,328.15): 
    print(f"digester T {T} by its parameter:",[round(x,6) for x in through(b2()[0],y,q.at[iT].set(T))])
    p2,_=b2(T); q2=p2._coerce_params(bsm2_parameters(a1,ad)); q2=q2.at[iT].set(p2.default_parameters()[iT]); print("     by its condition          :",[round(x,6) for x in through(p2,y,q2)])
    p3,_=b2(T,Top=T); print("     and T_op = T              :",[round(x,6) for x in through(p3,y,q.at[iT].set(T))])
g=lambda T:p.derivative(y,params=q.at[iT].set(T)); 
for T in (308.15,325.):
  a=jax.jacfwd(g)(T); h=(g(T+1e-3)-g(T-1e-3))/2e-3; r=jax.grad(lambda T:jnp.sum(g(T)*jnp.arange(y.size)))(T); print("gradient by T at",T,"max rel err",float(jnp.max(jnp.abs(a-h)/(jnp.abs(h)+1e-6*jnp.max(jnp.abs(h))))),"reverse",float(r),float(jnp.sum(a*jnp.arange(y.size))))
