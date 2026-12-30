# where the dict race is: one thread releases in a loop while three trace and compile fresh functions
import warnings,sys; warnings.simplefilter("ignore")
import aquakin,jax,jax.numpy as jnp,time,threading,traceback,equinox as eqx
from aquakin.integrate import trace_release as tr
mode=sys.argv[1]; stop=time.time()+float(sys.argv[2]); seen={}; n=[0,0]
def log(who,e):
  tb=traceback.extract_tb(e.__traceback__)[-1]; k=(who,type(e).__name__,str(e)[:60],f"{tb.filename.split('site-packages/')[-1]}:{tb.lineno} {tb.name}"); seen[k]=seen.get(k,0)+1
def work(j):
  k=0
  while time.time()<stop:
    k+=1
    try:
      c=j*1000.+k
      @eqx.filter_jit
      def f(x): return jax.lax.scan(lambda a,b:(a*c+jnp.sin(b),a),x,jnp.arange(5.))[0]
      jax.grad(lambda z:f(z))(1.5); jax.vmap(f)(jnp.arange(3.)); n[0]+=1
    except Exception as e: log("compiling",e)
def rel():
  while time.time()<stop:
    try: 
      if mode=="traces": tr.release_traces()
      elif mode=="everything": tr.release_traces(); jax.clear_caches()
      n[1]+=1; time.sleep(.002)
    except Exception as e: log("releasing",e)
th=[threading.Thread(target=work,args=(j,)) for j in range(3)]+([threading.Thread(target=rel)] if mode!="none" else []); [t.start() for t in th]; [t.join() for t in th]
print(mode,"compiles",n[0],"releases",n[1]); [print("   ",v,k) for k,v in seen.items()]
