"""Compile, edit the live plant every way, check compiled unchanged, live = freshly built with the edit, recompiled = fresh.
RIGHT for the edited plant: the same plant built that way from scratch. RIGHT for the compiled: its own numbers before the edit."""
import warnings; warnings.simplefilter("ignore")
import sys,copy; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/units")
from common import tiny, np, jnp, jax, aquakin
from aquakin.plant import *
from aquakin.plant.influent import InfluentSeries, InfluentExpression
print(aquakin.__file__)
M=tiny()
def tank(n,V,ports=("in",),**k): return CSTRUnit(name=n,model=M,volume=V,input_port_names=list(ports),conditions={"T":293.15},**k)
def build(V=100.,Qp=30.,QA=10.,ratio=None,T=None,extra=False,arr=None,cv=100.):
    p=Plant("p",time_unit="d")
    p.add_unit(MixerUnit("mix",["fresh","rec"],M))
    p.add_unit(tank("a",V)); p.add_unit(tank("b",50.))
    p.add_unit(SetpointSplitter("sp",M,{"rec":Qp},"out"))
    p.connect("mix","a");p.connect("a","b"); p.connect("b","sp"); p.connect("sp.rec","mix.rec")
    p.add_unit(tank("c",20.)); p.connect("sp.out","c")
    if extra: p.add_unit(tank("d",80.)); p.connect("c","d")
    c=np.tile([cv,0,200.,1,1],(3,1)); 
    p.add_influent("feed",InfluentSeries(t=np.array([0.,1.,2.]),Q=np.array([QA,2*QA,QA]),C=c,model=M,T=None),to="mix.fresh")
    if T: p.set_temperature(T)
    p.effluent_endpoint="c.out"
    return p
te=jnp.linspace(0,1.5,5)
def num(p):
    s=p.solve((0.,1.5),t_eval=te)
    return np.concatenate([np.asarray(s.state).ravel(),np.asarray(p.stream(s,"sp.out").Q),np.asarray(p.stream(s,"c.out").C).ravel(),[p.mass_balance(s,components=("COD",))["COD"].outflow],np.asarray(p.steady_state().state)])
def rel(a,b): return "shape" if a.shape!=b.shape else float(np.max(np.abs(a-b))/np.max(np.abs(a)))
def e_vol(p): p.units["a"].volume=200.
def e_pump(p): p.units["sp"].output_port_flows["rec"]=60.
def e_inf(p): p.influents["feed"].Q=jnp.array([20.,40.,20.])
def e_infgiven(p): p._influents_added["feed"].Q=np.array([20.,40.,20.])
def e_add(p): p.add_unit(tank("d",80.)); p.connect("c","d")
def e_rm(p): 
    s=p.influents["feed"]; p.remove_influent("feed"); p.add_influent("feed",InfluentSeries(t=np.array([0.,1.,2.]),Q=np.array([20.,40.,20.]),C=s.C,model=M),to="mix.fresh")
E={"volume":(e_vol,dict(V=200.)),"pump dict":(e_pump,dict(Qp=60.)),"influent Q":(e_inf,dict(QA=20.)),"given influent Q":(e_infgiven,dict(QA=20.)),"add unit":(e_add,dict(extra=True)),"re-add influent":(e_rm,dict(QA=20.))}
b0=num(build())
for k,(f,kw) in E.items():
  for solved_first in (False,True):
    p=build()
    if solved_first: num(p)
    c=p.compile(); 
    f(p); c0=num(c); r=num(p); c2=p.compile(); w=num(build(**kw))
    print(f"{k:18s} solved first {solved_first}: compiled vs before {rel(b0,c0)}  live vs fresh {rel(w,r)}  recompiled vs fresh {rel(w,num(c2))} compiled again {rel(b0,num(c))} moved {rel(b0,w)}",flush=True)
# overrides
p=build(); c=p.compile(); q=p.parameter_values({"sp.rec":60.,"a.volume":200.}) if "a.volume" in p.parameter_names() else None
f=build(V=200.,Qp=60.)
if q is not None: print("params override", rel(np.asarray(f.solve((0.,1.5),t_eval=te).state),np.asarray(c.solve((0.,1.5),t_eval=te,params=q).state)))
s=c.solve((0.,1.5),t_eval=te,params=q); s2=f.solve((0.,1.5),t_eval=te)
print("streams at override", rel(np.asarray(f.stream(s2,"sp.rec").Q),np.asarray(c.stream(s,"sp.rec").Q)))
