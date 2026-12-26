"""1 the changed attributes when a caller already relied on them; 2 two reactors of one model; 3 fits etc.; compares side by side."""
import sys,warnings; warnings.simplefilter("ignore")
sys.argv=["x"]; src=open("edit.py").read().split("for kind in sys.argv")[0]; exec(src)
def show(l,f):
    try: v=f(); print(f"{l}: {v}",flush=True)
    except Exception as e: print(f"{l}: {type(e).__name__}: {str(e)[:230]}",flush=True)
m=model(); p=m.default_parameters(); 
# two reactors, one model, different grids, in turn; closed form exp(-k L/v)
k=float(p[0])
a=PlugFlowReactor(m,cond(),n_points=5,length=2.,velocity=.5,**kw()); b=PlugFlowReactor(m,cond(7),n_points=5,length=1.,velocity=.5,**kw())
for i in range(2):
    for n,r,L in(("a",a,2.),("b",b,1.)): show(f"turn {i} {n}: exit/closed form-1",lambda:float(r.solve(C0,params=p).C[-1,0]/np.exp(-k*L/.5)-1))
x=mk("disp",model=m); g=AG(length=2.,n_cells=6)
for i in range(2):
    for n,o in(("6 cells",dict()),("L=1",dict(length=1.)),("v=1",dict(velocity=1.))): show(f"disp {n}",lambda:sol("disp",mk("disp",model=m,**o))[-1].ravel()[:2])
# velocity loop on one dispersed reactor, the way a user scans flow
def scan():
    r=mk("disp"); o=[]
    for v in(.25,.5,1.): r.velocity=v; o.append(float(sol("disp",r)[-1].ravel()[0]))
    return o
show("scan velocity by assignment",scan); show("scan velocity by building",lambda:[float(sol("disp",mk("disp",velocity=v))[-1].ravel()[0]) for v in(.25,.5,1.)])
def scanL():
    r=mk("pfr"); o=[]
    for L in(.5,1.,2.): r.length=L; o.append(float(sol("pfr",r)[-1,0]))
    return o
show("pfr length by assignment",scanL); show("pfr closed form",lambda:[float(np.exp(-k*L/.5)) for L in(.5,1.,2.)])
# library functions that take a reactor
obs=lambda s:s.C[:,0]
for kind in("batch","pfr","disp","tis","bio","track"):
    r=mk(kind); P=r.model.default_parameters(); n=[list(r.model.parameters)[0]]
    ts=(0.,3.); t=np.linspace(.5,3.,5)
    show(f"{kind} steady",lambda:np.asarray(getattr(r.steady_state(jnp.array([1.,0.]) if kind!="bio" else jnp.ones((4,2)),params=P),"C",0)).ravel()[-2:]) if hasattr(r,"steady_state") else None
    show(f"{kind} check_gradient/jacrev",lambda:np.asarray(jax.jacrev(lambda q:jnp.sum(r.solve(*args(kind,r),params=q).C))(P)))
    show(f"{kind} jit first use",lambda:np.asarray(jax.jit(lambda q:r.solve(*args(kind,r),params=q).C)(P)).ravel()[-2:])
    show(f"{kind} vmap",lambda:np.asarray(jax.vmap(lambda q:r.solve(*args(kind,r),params=q).C)(jnp.stack([P,2*P]))).reshape(2,-1)[:,-2])
    if kind=="batch":
        C=np.asarray(r.solve(C0,(0.,3.),jnp.asarray(t),params=P).C)[:,0]
        show("calibrate",lambda:np.asarray(aquakin.calibrate(r,C0=C0,observations=C,t_obs=t,observed_species=["A"],free_params=n).params_named) if False else aquakin.calibrate(r,C0,t,C[:,None],observed_species=["A"],free_params=n))
        show("monte_carlo",lambda:type(aquakin.monte_carlo).__name__)
# subclass / own attribute
class Mine(DispersedFlowReactor):
    def __init__(self,*a,**k): super().__init__(*a,**k); self.tag="x"
show("subclass",lambda:Mine(model(),cond(),AG(2.,6),.5,dispersion=.1).tag)
def sub2():
    class M2(DispersedFlowReactor):
        def __init__(self,m,c): self.length=9.; super().__init__(m,c,AG(2.,6),.5,dispersion=.1)
    return M2(model(),cond()).length
show("subclass sets length first",sub2)
