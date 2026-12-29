import warnings,sys,copy,pickle,time,gc,dataclasses,numpy as np,jax,jax.numpy as jnp,aquakin
from aquakin.plant import *
from aquakin.plant import Plant
m=aquakin.load_model("asm1"); F={"SI":30.,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.}
def mk():
  p=Plant("p",time_unit="d")
  p.add_unit(MixerUnit("mix",input_port_names=["feed","ras"],model=m)); p.add_unit(CSTRUnit("anox",m,300.,["in"],conditions={"T":293.15})); p.add_unit(CSTRUnit("aer",m,700.,["in"],conditions={"T":293.15},aeration=Aeration(kla=120.,do_sat=8.)))
  p.add_unit(IdealClarifier("clar",m,underflow_Q=600.)); p.add_unit(SetpointSplitter("spl",m,{"ras":580.},"was"))
  p.connect("mix.out","anox.in"); p.connect("anox.out","aer.in"); p.connect("aer.out","clar.inlet"); p.connect("clar.underflow","spl.in"); p.connect("spl.ras","mix.ras")
  p.add_influent("feed",m.influent(F,Q=500.),to="mix.feed"); p.named_streams["effluent"]="clar.overflow" ; return p
TE=np.array([0.5,1.])
def sv(p,**k):
  s=p.solve((0.,1.),t_eval=TE,**k); return s
def num(s): return np.concatenate([np.asarray(s.state).ravel(),np.asarray(s.stream("clar.overflow").C).ravel(),np.asarray(s.stream("spl.was").Q).ravel()])
bad=0
def eq(tag,a,b,tol=0.):
  global bad; a,b=np.asarray(a),np.asarray(b); d=np.max(np.abs(a-b)) if a.shape==b.shape else np.inf; ok=d<=tol; bad+=not ok; print(f"{'same' if ok else 'DIFFERENT %.2e'%d} {tag}",flush=True)
def T(tag,f):
  global bad
  try: return f()
  except Exception as e: bad+=1; print("RAISES",tag,type(e).__name__,str(e)[:260],flush=True)
def q(p,Q): p.influents["feed"]=dataclasses.replace(p.influents["feed"],Q=p.influents["feed"].Q*0+Q)
ED={"volume":lambda p:setattr(p.units["aer"],"volume",900.),"kla":lambda p:setattr(p.units["aer"],"aeration",Aeration(kla=60.,do_sat=8.)),"kla in place":lambda p:setattr(p.units["aer"].aeration,"kla",60.) ,"underflow":lambda p:setattr(p.units["clar"],"underflow_Q",700.),
 "ras flow in dict":lambda p:p.units["spl"].output_port_flows.__setitem__("ras",400.),"influent Q":lambda p:q(p,800.),"conditions in dict":lambda p:p.units["aer"].conditions.__setitem__("T",283.15),"set_temperature":lambda p:p.set_temperature(10.),
 "unit added":lambda p:(p.add_unit(CSTRUnit("post",m,200.,["in"],conditions={"T":293.15})),p.connect("clar.overflow","post.in")),"initial":lambda p:setattr(p.units["aer"],"initial_concentrations",2*m.default_concentrations()),"recycle_passes":lambda p:setattr(p,"recycle_passes",1)}
if __name__=="__main__":
  warnings.simplefilter("ignore")
  base=num(sv(mk())); 
  for k,e in ED.items():
    def go():
      p=mk(); s0=sv(p); y=p.initial_state(); n0=num(s0); eq(k+": first",n0,base)
      e(p); f=mk(); e(f); dy=f.initial_state()
      # read without a solve, right after the edit
      eq(k+": derivative after edit, no solve",p.derivative(dy),f.derivative(dy)); eq(k+": outputs_at",*[np.array([float(v.Q) for v in x.outputs_at(0.,dy).values()] if isinstance(x.outputs_at(0.,dy),dict) else 0) for x in (p,f)])
      s1=sv(p); eq(k+": solved after edit",num(s1),num(sv(f))); eq(k+": old solution reads as before",num(s0),n0)
      eq(k+": old solution's plant solves as before",num(sv(s0.plant)),n0) if hasattr(s0.plant,"solve") else None
      eq(k+": again the new",num(sv(p)),num(s1)); eq(k+": steady",p.steady_state(max_iter=60,fallback=False).state,f.steady_state(max_iter=60,fallback=False).state)
    T(k,go)
  print("BAD",bad)
