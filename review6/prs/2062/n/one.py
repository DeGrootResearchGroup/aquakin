exec(open("2062/n/h.py").read())
# RIGHT = 6400 saves/d trapezoid at phase switches, cross-checked by the plant's own ledger
def fine(p,T,w,k=1.,**kw): 
    f=p.solve((0,T*k),t_eval=jnp.linspace(0,T*k,int(T*4800)+1),rtol=1e-8,**kw); return ev(p,f,w).carbon.direct_n2o
p=Plant("p",time_unit="d"); p.add_unit(mk("r")); fd(p,"r.in")
R=fine(p,3.,None); Rw=fine(p,3.,(1.,2.5)); 
for tag,t in [("even 13",np.linspace(0,3,13)),("even 73",np.linspace(0,3,73)),("uneven random 40",np.r_[0,np.sort(np.random.default_rng(0).uniform(0,3,38)),3]),("only ends",np.array([0.,3.]))]:
    s=p.solve((0,3.),t_eval=jnp.asarray(t),balance=True,rtol=1e-8); ln("balance "+tag,ev(p,s),R)
s=p.solve((0,3.),t_eval=jnp.linspace(0,3,13),balance=True,rtol=1e-8); ln("balance window on saves (1,2.5)",ev(p,s,(1.,2.5)),Rw)
e=ev(p,s,(1.1,2.6)); print("window off saves reported",e.window); ln("balance window off saves",e,fine(p,3.,tuple(e.window)))
s=p.solve((0,72.),t_eval=jnp.linspace(0,72,13),time_unit="h",balance=True,rtol=1e-8); ln("solve in h, balance",ev(p,s),R)
ln("solve in h, balance window (24,60)",ev(p,s,(24.,60.)),Rw)
s=p.solve((0,72.),t_eval=jnp.linspace(0,72,14401),time_unit="h",rtol=1e-8); ln("solve in h, fine",ev(p,s),R)
from aquakin.plant import direct_n2o_emission
s=p.solve((0,3.),t_eval=jnp.linspace(0,3,13),balance=True,rtol=1e-8); print("direct_n2o_emission",direct_n2o_emission(p,s),R)
ed=[]
f=p.solve((0,3.),t_eval=jnp.linspace(0,3,13),balance=True,rtol=1e-8); mb=p.mass_balance(f); print("ledger",mb.gas_detail,"closure",[ (k,v) for k,v in vars(mb).items() if 'clos' in k or 'resid' in k])
# saved + reopened
d=tempfile.mkdtemp()
import inspect
def sv():
    sfile=d+"/x"; f.save(sfile); from aquakin.plant.saved import load_results
    try: g=PlantSolution.load(sfile,p)
    except Exception as x: print("load",type(x),x); g=load_results(sfile); print([a for a in dir(g) if a[0]!="_"]); return
    print("flux kept",g.boundary_flux is not None); ln("reopened balance 13 saves",ev(p,g),R)
tr("save",sv)
t0=time.time(); 
