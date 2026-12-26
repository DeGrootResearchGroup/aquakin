"""Overrides on a compiled plant: params, design influent, operating scales, y0, time unit, events, calibrate, save.
RIGHT = a plant built with the overridden values (or a central difference between such plants)."""
import warnings; warnings.simplefilter("ignore")
import sys,tempfile,time; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/units")
from common import tiny, np, jnp, jax, aquakin
from aquakin.plant import *
from aquakin.plant.influent import InfluentSeries, InfluentExpression
M=tiny()
def tank(n,V,**k): return CSTRUnit(name=n,model=M,volume=V,input_port_names=["in"],conditions={"T":293.15},**k)
# stateless loop (#1939/#1940): two feeds into a mixer, splitter pump back to mixer, then a tank
def build(Qp=30.,sQ=1.,sC=1.,vary=False,V=100.,T=None):
    p=Plant("p",time_unit="d")
    p.add_unit(MixerUnit("mix",["f1","f2","rec"],M)); p.add_unit(SetpointSplitter("sp",M,{"rec":Qp},"out")); p.add_unit(tank("a",V))
    p.connect("mix","sp"); p.connect("sp.rec","mix.rec"); p.connect("sp.out","a")
    q=f"{10*sQ}*(1+0.5*sin(6*t))" if vary else 10.*sQ
    p.add_influent("f1",InfluentExpression(M,Q=q,composition={"A":100.*sC,"XI":7.},T=T),to="mix.f1")
    p.add_influent("f2",InfluentExpression(M,Q=5.,composition={"A":10.},T=T),to="mix.f2"); return p
te=jnp.linspace(0,2.,5)
S=lambda p,**k:np.asarray(p.solve((0.,2.),t_eval=te,**k).state)
rel=lambda a,b:float(np.max(np.abs(np.asarray(a)-np.asarray(b)))/np.max(np.abs(np.asarray(a))))
def tr(n,f):
    try: r=f()
    except Exception as e:
        import traceback; traceback.print_exc(limit=-6); r=f"RAISES {type(e).__name__}: {str(e)[:250]}"
    print(n,r,flush=True)
p=build(vary=True); c=p.compile()
print("names",[n for n in p.parameter_names() if not n.startswith("tiny")])
tr("solve varying: vs no-loop closed route (pump 0)",lambda:(rel(S(build(Qp=1e-9,vary=True)),S(c)),rel(S(p),S(c))))
q={"sp.rec":300.,"a.volume":50.}; q={k:v for k,v in q.items() if k in p.parameter_names()}
tr(f"params {q}",lambda:rel(S(build(Qp=300.,vary=True,V=50. if "a.volume" in q else 100.)),S(c,params=c.parameter_values(q))))
p=build(); c=p.compile(); p.influents["f1"].Q; 
def des(P,Q,C): 
    s=P.influents["f1"]; v=np.zeros(5); v[0]=100*C; v[3]=7
    return np.asarray(P.steady_state(design={"influent":{"f1":{"Q":jnp.asarray(10.*Q),"C":jnp.asarray(v)}}}).state)
for Q,C in ((2,1),(1,2)): tr(f"steady design Q x{Q} C x{C}",lambda:(rel(build(sQ=Q,sC=C).steady_state().state,des(c,Q,C)),"moved",rel(build().steady_state().state,des(c,Q,C))))
op=[{"kind":"influent_flow","port":"f1"},{"kind":"influent_concentration","port":"f1","species":"A"}]
h=1e-4
fdQ=(np.asarray(build(sQ=1+h).steady_state(tol=1e-10).state)-np.asarray(build(sQ=1-h).steady_state(tol=1e-10).state))[0]/(2*h)
fdC=(np.asarray(build(sC=1+h).steady_state(tol=1e-10).state)[0]-np.asarray(build(sC=1-h).steady_state(tol=1e-10).state)[0])/(2*h)
print("FD",fdQ,fdC)
of=lambda y,*a:y[0]
for nm,P in(("compiled",c),("live",p)):
    tr(nm+" steady sens",lambda:np.asarray(P.steady_state_sensitivity(output_fn=lambda *a:a[-2][:1] if False else jnp.atleast_1d(a[0] if jnp.ndim(a[0]) else a[1])[:1],wrt=[],operating=op,mode="forward")))
import inspect; from aquakin.plant import sensitivity as s_
i=inspect.getdoc(s_.steady_state_sensitivity); print(i[i.find("output_fn"):][:500])
# edits after sensitivities compiled: programs must not be shared with live
def flux(P): return np.asarray(P.dynamic_sensitivity(output_fn=lambda sol:sol.state[-1,:1],t_span=(0.,2.),operating=op,wrt=["tiny.r1.k"],mode="forward"))
tr("dyn sens compiled",lambda:flux(c)); tr("dyn sens live",lambda:flux(p))
fd=lambda k:(S(build(**{k:1+h}),rtol=1e-10)[-1,0]-S(build(**{k:1-h}),rtol=1e-10)[-1,0])/(2*h)
print("FD dyn",fd("sQ"),fd("sC"))
p.units["a"].volume=40.
tr("after edit: compiled",lambda:flux(c)); tr("after edit: live",lambda:flux(p)); tr("fresh V=40",lambda:flux(build(V=40.)))
# grad through compiled built inside jit; feed traced
def loss(Q,comp):
    z=build(); z.influents["f1"]=InfluentSeries(t=jnp.array([0.,2.]),Q=jnp.array([Q,Q]),C=jnp.tile(jnp.array([100.,0,0,7.,0]),(2,1)),model=M)
    z=z.compile() if comp else z
    return z.solve((0.,2.)).state[-1,0]
tr("grad by traced feed compiled / live / FD(scaled)",lambda:(float(jax.jacfwd(lambda x:loss(x,True))(10.)) ,))
tr("grad reverse",lambda:(float(jax.grad(lambda x:loss(x,True))(10.)),float(jax.grad(lambda x:loss(x,False))(10.)),fd("sQ")/10))
# saved results
p=build(vary=True); c=p.compile(); s=c.solve((0.,2.),t_eval=te); s1=p.solve((0.,2.),t_eval=te)
d1,d2=tempfile.mkdtemp()+"/x",tempfile.mkdtemp()+"/y"
def sv():
    s.save(d1,streams=["sp.rec"]); s1.save(d2,streams=["sp.rec"])
    import subprocess; return repr(subprocess.run(["diff","-r",d1,d2],capture_output=True,text=True).stdout[:300])
tr("save compiled vs live diff",sv)
