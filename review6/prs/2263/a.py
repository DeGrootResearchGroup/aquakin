# clearing during a trace: every mode, released at every program, against never released
import warnings,sys; warnings.simplefilter("ignore")
import aquakin,jax,jax.numpy as jnp,numpy as np,time
from aquakin.plant import *; from aquakin.plant import Plant; from aquakin.integrate import trace_release as tr
m=aquakin.load_model("asm1")
def mk(v=100.):
  p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit("t",m,v,["i"],conditions={"T":293.15})); p.add_unit(IdealClarifier("c",m,underflow_Q=60.)); p.add_unit(SetpointSplitter("s",m,{"ras":55.},"was")); p.add_unit(MixerUnit("x",["f","r"],m)); p.connect("x.out","t.i"); p.connect("t.out","c.inlet"); p.connect("c.underflow","s.in"); p.connect("s.ras","x.r"); p.add_influent("f",m.influent({"SS":50.,"XB_H":30.,"SO":2.,"SNH":20.,"SALK":7.},Q=100.),to="x.f"); return p
n0=[0,0]; ort,occ=tr.release_traces,jax.clear_caches
def rt(): n0[0]+=1; ort()
def cc(): n0[1]+=1; occ()
tr.release_traces=rt; jax.clear_caches=cc
def modes():
  p=mk(); q=p.default_parameters(); y=p.initial_state(); T=jnp.array([.5,1.]); i=p.parameter_index([n for n in p.parameter_names() if n.endswith("muH")][0]); fwd=aquakin.DifferentiationConfig(mode="forward")
  f=lambda v,**k:p.solve((0.,1.),t_eval=T,y0=y,params=q.at[i].set(v),**k).state[-1].sum(); v=float(q[i]); V=jnp.array([v,v*1.1,v*.9])
  yield "solve",lambda:f(v)
  yield "grad",lambda:jax.grad(f)(v)
  yield "jit grad",lambda:jax.jit(jax.grad(f))(v)
  yield "vmap",lambda:jax.vmap(f)(V)
  yield "vmap grad",lambda:jax.vmap(jax.grad(f))(V)
  yield "jit vmap grad",lambda:jax.jit(jax.vmap(jax.value_and_grad(f)))(V)[1]
  yield "grad of a function with two solves",lambda:jax.grad(lambda z:f(z)*f(1.05*z))(v)
  yield "jacfwd",lambda:jax.jacfwd(lambda z:f(z,diff=fwd))(v)
  yield "lax.map",lambda:jax.lax.map(f,V)
  yield "scan of grads",lambda:jax.lax.scan(lambda c,z:(c+jax.grad(f)(z),c),0.,V)[0]
  yield "steady",lambda:p.steady_state(params=q,fallback=False,check_washout=False).state
  yield "grad steady",lambda:jax.grad(lambda z:p.steady_state(params=q.at[i].set(z),fallback=False,check_washout=False).state.sum())(v)
  yield "events",lambda:p.solve((0.,1.),t_eval=T,y0=y,events=[aquakin.Event(at_times=[.4],apply=lambda t,s,pp:s*1.1)] ).state
  yield "sensitivity",lambda:p.solve_sensitivity(q,[p.parameter_names()[i]],t_span=(0.,1.),t_eval=T,y0=y)[2]
  yield "adjoint",lambda:p.adjoint_trajectory
if __name__=="__main__":
  R={}
  for tag,(pb,ms) in {"never":(float("inf"),float("inf")),"traces each":(1,float("inf")),"everything each":(1,0.)}.items():
    tr.PROGRAMS_BETWEEN,tr.MAPS_SHARE=pb,ms; R[tag]={}
    for name,g in modes():
      a,s=tr._added,time.time(); n0[:]=[0,0]
      try: x=np.asarray(g()); R[tag][name]=x
      except Exception as e: R[tag][name]=None; print(tag,name,"RAISES",type(e).__name__,str(e)[:160],flush=True); continue
      if x.dtype==object: continue
      ref=R["never"][name]; print(f"{tag:16s} {name:36s} counted {tr._added-a if tag=='never' else n0} {'' if ref is None else 'identical' if np.array_equal(x,ref) else 'DIFFERENT %.2e'%np.max(np.abs(x-ref))} {time.time()-s:.1f}s",flush=True)
