"""Every case plant of the operating-parameter tests on three clocks, traced settings, users' own units, bounds as users write them; timings."""
src=open("ok1.py").read(); exec(src[:src.index("for lab,ae in")])
import dataclasses
from dataclasses import dataclass,InitVar,field
sys.path.insert(0,os.path.dirname(os.path.dirname(aquakin.__file__)))
# traced settings: the plant built inside grad / jit / vmap
def built(x,which):
    if which=="uv": u=UVUnit("u",a,10.,x,d10=20.)
    if which=="cl": u=ChlorineContactUnit("u",a,10.,x,ct_per_log=1.)
    if which=="st": u=StorageTank("u",a,100.,output_flow=x)
    if which=="delay": u=HydraulicDelayUnit("u",a,tau=.01,initial_flow=x)
    if which=="cl2": u=IdealClarifier("u",a,underflow_Q=x)
    if which=="aer": u=CSTRUnit("u",a,1000.,["in"],conditions={"T":288.15},aeration=Aeration(kla=100.,do_sat=x))
    if which=="kla": u=CSTRUnit("u",a,1000.,["in"],conditions={"T":288.15},aeration=Aeration(kla=x))
    if which=="mbr": u=MBRUnit("u",a,volume=1000.,input_port_names=["in"],waste_flow=10.,membrane_area=2000.,fouling_rate=x,conditions={"T":288.15})
    if which=="ifas": u=IFASUnit("u",a,volume=1000.,input_port_names=["in"],specific_surface_area=500.,fill_fraction=.4,biofilm_thickness=4e-4,diffusivity=x*1e-4,conditions={"T":293.15})
    if which=="tak": u=TakacsClarifier("u",a,area=1500.,height=4.,underflow_Q=100.,init_feed_tss=x)
    P=Plant("p",time_unit="d"); P.add_unit(u); P.add_influent("feed",a.influent(FEED,Q=1000.),to="u."+u.input_ports[0]); return P.solve((0.,.02)).state[-1].sum()
for w,x in (("uv",5.),("cl",5.),("st",10.),("delay",10.),("cl2",10.),("aer",8.),("kla",100.),("mbr",1.),("ifas",1.),("tak",3000.)):
    t("plain "+w,lambda:float(built(x,w))); t("built inside jax.jit "+w,lambda:float(jax.jit(lambda z:built(z,w))(x))); t("built inside jax.grad "+w,lambda:float(jax.grad(lambda z:built(z,w))(x)))
def ser(x): return InfluentSeries(t=jnp.array([0.,1.]),Q=jnp.full(2,1000.),C=jnp.tile(a.concentrations(FEED,base="zero"),(2,1))*x,model=a)
t("influent built inside grad",lambda:float(jax.grad(lambda x:tank(feed=ser(x)).solve((0.,.02)).state[-1].sum())(1.)))
# a user's own unit
from aquakin.plant.units import StatelessUnit
@dataclass
class Mine(CSTRUnit):
    hrt: InitVar[float]=None
    def __post_init__(self,hrt): 
        if hrt is not None: self.volume=1000.*hrt
        super().__post_init__()
@dataclass
class Need(CSTRUnit):
    litres: InitVar[float]=0.
    def __post_init__(self,litres):
        if litres<=0: raise ValueError("litres must be given")
        self.volume=litres/1000.; super().__post_init__()
@dataclass
class Once(CSTRUnit):
    unitless: str="percent"
    pct: float=50.
    def __post_init__(self):
        if self.unitless=="percent" and self.pct<=1.: raise ValueError("pct is a percentage")
        self.pct=self.pct/100.; super().__post_init__()
for n,mk in (("InitVar with a default",lambda:Mine("tank",a,1000.,["in"],conditions={"T":288.15},hrt=2.)),("InitVar the constructor needs",lambda:Need("tank",a,1.,["in"],conditions={"T":288.15},litres=1e6)),("constructor that converts",lambda:Once("tank",a,1000.,["in"],conditions={"T":288.15}))):
    def f():
        P=Plant("p",time_unit="d"); P.add_unit(mk()); P.add_influent("feed",a.influent(FEED,Q=1000.),to="tank.in"); return so(P),P.units["tank"].volume
    t("own unit: "+n,f)
# cases on their own clock
from tests.integration.test_operating_parameters import CASES
fx={"simple_model":aquakin.load_model_from_file(os.path.dirname(os.path.dirname(aquakin.__file__))+"/tests/fixtures/simple_model.yaml"),"asm1":a}
for n,c in CASES.items():
    for m in ("simple_model","asm1"):
        try: P=c.build(fx[m]); s0=P.solve((0.,.01)); print(f"case {n} {m} ok {float(np.asarray(s0.state)[-1].sum()):.10g} spec {len(P.to_spec())}",flush=True); break
        except Exception as e: err=f"{type(e).__name__}: {str(e)[:160]}"
    else: print("case",n,err,flush=True)
