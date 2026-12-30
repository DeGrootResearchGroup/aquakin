"""Plants, option on against default, both against a tight default solve."""
from common import *
import common, aquakin.plant as _p
for _n in dir(_p):
    if _n[0]!="_" and _n not in vars(common): setattr(common,_n,getattr(_p,_n))
sys.path.insert(0,'/tmp/claude-0/s/258095737608/scratchpad/pr/main')
from aquakin.plant import *
from aquakin.plant import Plant
sys.argv,av=["x"],sys.argv
common.PS=_p.PlantSensitivitySettings
import mix
FX='/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/'
sm=load_model_from_file(FX+'simple_model.yaml'); D={"d":1.,"h":24.,"s":86400.}
def comp(n,P,y,te,rts=((1e-4,None),(1e-6,None),(1e-8,None)),ev=None,tight=1e-10,p=None):
    te=jnp.asarray(te); sp=(0.,float(te[-1])); p=P.default_parameters() if p is None else p; kw={} if ev is None else dict(events=ev)
    ref=go(lambda:P.solve(sp,te,p,y0=y,rtol=tight,integrator=IC(max_steps=200000),**kw).state); print(n,"ref",ref[1],f"{ref[2]:.0f}s",flush=True)
    for rt,at in rts:
        A=P.solve; o=[go(lambda:P.solve(sp,te,p,y0=y,rtol=rt,atol=at,integrator=IC(x),**kw).state) for x in(False,True)]
        a=ref[0]*0+ (at if at is not None else 0); 
        if at is None:
            from aquakin.plant import dynamic_solve
            a=np.broadcast_to(np.asarray(P._resolve_atol(None,rt)) if hasattr(P,"_resolve_atol") else 1e-3*rt/1e-6*1e-2,ref[0].shape)
        line(n+f" atol {at}",rt,ref[0],*o,a)
def tank(law,unit="s",const=None):
    P=Plant("p",time_unit=unit); P.add_unit(CSTRUnit("t",model=sm,volume=10.,input_port_names=["i"],conditions={"T":293.15}))
    P.add_influent("f",InfluentExpression(sm,Q="1.0",composition={"A":law},constants=const),to="t.i"); return P,jnp.array([0.,0.])
def sw():
    for n,law in(("step pulse","5*(step(t-300)-step(t-302))"),("mod pulse","5*step(2-mod(t,50))"),("max(sin)","5*max(sin(0.2*t),0)"),("clip","clip(0.1*(t-200),0,3)"),("long quiet then step","5*step(t-20000)")):
        T=20050. if "quiet" in n else 400.
        try: P,y=tank(law)
        except Exception as e: print(n,str(e)[:200]); continue
        comp(n,P,y,np.unique(np.concatenate([np.linspace(10,T*.7,5),np.linspace(T*.72,T,25)])),rts=((1e-4,1e-7),(1e-6,1e-9),(1e-8,1e-11)))
def evs():
    m=sm; c=SpatialConditions.uniform(1,T=293.15); p=m.default_parameters(); k=float(p[0]); te=np.linspace(1,60,30)
    # refill A to 1 whenever it falls to 0.3 ; period ln(1/.3)/k
    per=np.log(1/.3)/k; R=np.exp(-k*np.mod(te,per)); 
    for lab,e,r in(("state event refill",[Event(cond_fn=lambda t,y,a:y[0]-.3,direction=-1,apply=lambda t,y,a:y.at[0].set(1.))],R),("dose events",[Event(at_times=[5.,20.,20.5],apply=lambda t,y,a:y.at[0].add(1.))],np.exp(-k*te)+sum((te>s)*np.exp(-k*(te-s)) for s in(5.,20.,20.5)))):
        for rt in(1e-4,1e-6,1e-8):
            o=[go(lambda:BatchReactor(m,c,settings=SolverSettings(rtol=rt,atol=rt*1e-3,integrator=IC(x))).solve(jnp.array([1.,0.]),(0.,60.),jnp.asarray(te),params=p,events=e).C[:,0]) for x in(False,True)]; line(lab,rt,r,*o,rt*1e-3)
def sbr():
    from tests import conftest as CF
    s=load_model_from_file(FX+'sbr_decay_model.yaml'); f=CF.make_small_sbr_plant; make=(f.__wrapped__ if hasattr(f,'__wrapped__') else f.__pytest_wrapped__.obj)(s)
    for k in("batch","storage","continuous"):
        P=make(k,initial_fraction=.45); comp(f"sbr {k}",P,P.initial_state(),[3.,13.,22.,30.,45.,60.,81.],rts=((1e-4,1e-5),(1e-6,1e-7),(1e-8,1e-9)))
def rec():
    for u in("d","h","s"):
        P,y=mix.fbrecycle(u,True); comp(f"recycle+PI [{u}]",P,y,np.array([.1,.5,1.,1.5,2.])*D[u],rts=((1e-4,1e-3),(1e-6,1e-5),(1e-8,1e-7)) if u=="d" else ((1e-6,1e-5),),tight=1e-9)
def pre():
    for n,ds in(("precipitation_struvite_calcite",{}),("precipitation_metal_phosphate_bounded",{"S_Fe3":5.,"S_PO4":4.}),("precipitation_metal_phosphate",{"S_Fe3":5.,"S_PO4":4.})):
        P,y=mix.precip("d",n,ds); comp("plant "+n,P,y,np.array([.1,.5,1.,2.,3.]),rts=((1e-4,1e-5),(1e-6,1e-7),(1e-8,1e-9)),tight=1e-9)
def bsm():
    from pl import PL
    P,y,p=PL["bsm1cl"][0](); comp("BSM1 closed loop, rain",P,y,np.linspace(.1,1.5,12),rts=((1e-4,1e-3),(1e-6,1e-5)),tight=1e-8,p=p)
for a in av[1:]: globals()[a]()
