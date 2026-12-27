"""Every metric function on random water of every shipped model and parameter set, default and changed parameters: base against branch, to the last bit."""
import warnings,json,sys,numpy as np,jax,jax.numpy as jnp; warnings.simplefilter("ignore")
import aquakin; print(aquakin.__file__); from aquakin.schema.loader import shipped_model_names; from aquakin import *
o={}
def put(k,f):
    try: v=f(); o[k]=[float(x).hex() for x in np.ravel(np.asarray(v))]
    except Exception as e: o[k]=type(e).__name__+": "+str(e)[:160]
from aquakin.plant.measures import measure_map
for n in shipped_model_names():
    m=load_model(n); g=np.random.default_rng(1); C=g.uniform(.1,100.,(4,m.n_species)); p=np.asarray(m.default_parameters()); q=jnp.asarray(p*(1+.1*g.random(p.size))); t=jnp.array([0.,.1,.5,1.]); Q=jnp.array([1e3,2e3,1.5e3,900.])
    for a in("derived_COD","derived_BOD","derived_TKN","derived_TSS"): put(f"{n} {a}",lambda:globals()[a](jnp.asarray(C),m))
    put(f"{n} BOD params",lambda:derived_BOD(jnp.asarray(C),m,params=q)); put(f"{n} BOD f_P",lambda:derived_BOD(jnp.asarray(C),m,f_P=.1)); put(f"{n} BOD raw",lambda:derived_BOD(jnp.asarray(C),m,factor=.65)); put(f"{n} TKN i",lambda:derived_TKN(jnp.asarray(C),m,i_XB=.07,i_XP=.05))
    for lab,pp in(("",None),(" params",q)):
        put(f"{n} averages{lab}",lambda:list(effluent_averages(t,jnp.asarray(C),Q,m,params=pp).values())); put(f"{n} EQI{lab}",lambda:effluent_quality_index(t,Q,jnp.asarray(C),m,params=pp))
    for u in("h","s"): put(f"{n} EQI {u}",lambda:effluent_quality_index(t,Q,jnp.asarray(C),m,time_unit=u))
    put(f"{n} grad COD",lambda:jax.grad(lambda c:jnp.sum(derived_COD(c,m)))(jnp.asarray(C))); put(f"{n} grad EQI",lambda:jax.grad(lambda c:effluent_quality_index(t,Q,c,m))(jnp.asarray(C)))
    put(f"{n} jit averages",lambda:jax.jit(lambda c:effluent_averages(t,c,Q,m)["TKN"])(jnp.asarray(C))); put(f"{n} grad EQI wrt params",lambda:jax.grad(lambda z:effluent_quality_index(t,Q,jnp.asarray(C),m,params=z))(q))
json.dump(o,open(sys.argv[1],"w"))
