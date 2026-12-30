# whole plants: random parameters, loads and starts. Saves (converged, iterations, seconds, state); compare.py reads both versions
import warnings,sys; warnings.simplefilter("ignore")
import aquakin,jax,jax.numpy as jnp,numpy as np,time,pickle; from aquakin.plant import *; from aquakin.plant.bsm import *; from aquakin.plant.a2o import build_a2o
which=sys.argv[1]; out={}; N=int(sys.argv[2])
F={"SI":30.,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.}
def bsm1(name="asm1",closed=False):
  m=aquakin.load_model(name); p=(build_bsm1_closed_loop if closed else build_bsm1)(m); p.add_influent("feed",m.influent({k:v for k,v in F.items() if k in m.species},Q=18446.)); return p
P={"bsm1":bsm1,"bsm1cl":lambda:bsm1(closed=True),"n2o":lambda:bsm1("asmn_n2o",True)}
def bs2():
  m=bsm2_asm1_model(); g=aquakin.load_model("adm1"); p=build_bsm2(m,g,do_control=False); p.add_influent("feed",bsm2_constant_influent(m)); p._b=bsm2_parameters(m,g); return p
def a2():
  from aquakin.plant.a2o import a2o_influent
  m=aquakin.load_model("asm2d"); p=build_a2o(m); p.add_influent("feed",a2o_influent(m)); return p
P["bsm2"]=bs2; P["a2o"]=a2
p=P[which](); 
if not p.influents: print("no influent",which); sys.exit()
from aquakin.plant.a2o import a2o_warm_start
y0={'bsm2':bsm2_warm_start,'a2o':a2o_warm_start}.get(which,lambda p:p.initial_state())(p); base=getattr(p,'_b',None); base=p.default_parameters() if base is None else base; names=p.parameter_names(); R=np.random.default_rng(1)
f=np.asarray(p.derivative(y0)); t=time.time(); r=p.steady_state(params=base,fallback=False,check_washout=False); print(which,y0.size,"default",r.converged,r.iterations if hasattr(r,"iterations") else None,f"{time.time()-t:.1f}s",flush=True)
for i in range(N):
  amp=[.1,.3,.5][i%3]; q=jnp.asarray(np.asarray(base)*np.exp(R.normal(0,amp*.5,base.size))); 
  mask=np.array([n.endswith('.T') or any(s in n for s in ("split","frac","ratio","f_","i_X","Y")) for n in names]) ; mask=np.concatenate([mask,np.ones(max(0,base.size-mask.size),bool)])[:base.size]; q=jnp.where(jnp.asarray(mask),base,q)
  y=y0*jnp.asarray(1+R.uniform(-amp,amp,y0.size)); t=time.time()
  try: r=p.steady_state(params=q,y0=y,fallback=False,check_washout=False); out[i]=(bool(r.converged),int(r.iterations),time.time()-t,np.asarray(r.state),float(r.residual),np.asarray(q),np.asarray(y))
  except Exception as e: out[i]=(None,0,0,str(e)[:150]); 
pickle.dump(out,open(f"2262/l_{which}_{sys.argv[3]}.pkl","wb")); c=[o for o in out.values() if o[0] is not None]
print("  conv",sum(o[0] for o in c),"of",len(c),"raises",len(out)-len(c),"its med",np.median([o[1] for o in c]),"max",max(o[1] for o in c),"s mean",round(np.mean([o[2] for o in c]),3),"max",round(max(o[2] for o in c),2),set(o[3] for o in out.values() if o[0] is None))
