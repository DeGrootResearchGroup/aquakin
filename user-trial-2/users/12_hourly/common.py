import numpy as np, pandas as pd, aquakin, jax.numpy as jnp
from aquakin.plant import *
from aquakin.plant import fractionate, derived_BOD, derived_TSS, derived_TKN
GAL=3.785411784e-3; MGD=1e6*GAL; FT=0.3048; LB=0.45359237
model=aquakin.load_model("asm1")
def load():
    d=pd.read_csv("scada_hourly.csv"); d.index=pd.to_datetime(d.pop("Timestamp")); d.columns=["gpm","nh3","bod","tss","F"]
    full=d.reindex(pd.date_range(d.index[0],d.index[-1],freq="h"))
    miss=full.index[full.gpm.isna()]
    hod=d.groupby(d.index.hour).mean()
    for m in miss: full.loc[m]=hod.loc[m.hour]
    return full,miss
# COD:cBOD5 that makes the package's own raw-sewage BOD (0.65 x biodegradable COD) return the measured value
_one=fractionate(total_cod=1000.,tkn=100.,ammonia=69.,alkalinity=230.)
R_COD=1000./float(derived_BOD(model.concentrations({k:float(v) for k,v in _one.items()},base="zero"),model,factor=0.65))
def states(d,ratio=R_COD,tkn=1.45,alk=230.):
    f=fractionate(total_cod=d.bod.values*ratio,tkn=d.nh3.values*tkn,ammonia=d.nh3.values,alkalinity=np.full(len(d),alk))
    C=np.zeros((len(d),len(model.species)))
    for k,v in f.items(): C[:,model.species_index[k]]=v
    return C
V=0.9*MGD; AREA=6400*FT**2; H=14*FT; QR=1.4*MGD; QW=0.022*MGD
AIR=dict(do_sat=9.09,beta=0.95,alpha=0.5,temperature_correction=True)
SYS=AerationSystem(depth=14*FT,fouling_F=0.9,headloss_kpa=10.)
F2K=lambda F:(np.asarray(F)-32)/1.8+273.15
def series(d,ndays_before,reps=1,**kw):
    """hourly record from t=0; before it, `reps` copies of the record as start-up"""
    n=len(d); C=states(d,**kw); Q=d.gpm.values*1440*GAL; T=F2K(d.F.values)
    t=np.arange(-n*reps,n)/24.
    f=lambda a: np.concatenate([a]*(reps+1))
    return InfluentSeries(t=jnp.asarray(t),Q=jnp.asarray(f(Q)),C=jnp.asarray(f(C)),T=jnp.asarray(f(T)),model=model)
def mean_feed(d,**kw):
    C=states(d,**kw);Q=d.gpm.values*1440*GAL
    c=(C*Q[:,None]).sum(0)/Q.sum()
    return model.influent({s:float(v) for s,v in zip(model.species,c)},Q=float(Q.mean()),T=float((F2K(d.F.values)*Q).sum()/Q.sum()))
def build(feed,aer,extra=(),wire=(),qw=QW,ideal=False,mdl=None,holdup=True):
    m=mdl or model; p=aquakin.Plant("marcus",time_unit="d")
    p.add_unit(aquakin.CSTRUnit("basin",m,volume=V,input_port_names=["feed","ras"],conditions={"T":289.5},aeration=aer))
    p.add_unit(IdealClarifier("clarifier",m,underflow_Q=QR+qw) if ideal else TakacsClarifier("clarifier",m,area=AREA,height=H,underflow_Q=QR+qw,soluble_holdup=holdup))
    p.add_unit(SetpointSplitter("split",m,{"ras":QR},remainder_port="was"))
    for u in extra: p.add_unit(u)
    p.add_influent("feed",feed,to="basin.feed")
    p.connect("basin","clarifier" if ideal else "clarifier.inlet"); p.connect("clarifier.underflow","split"); p.connect("split.ras","basin.ras")
    for a,b in wire: p.connect(a,b)
    p.effluent_endpoint="clarifier.overflow"
    p.register_stream("effluent","clarifier.overflow"); p.register_stream("wastage","split.was"); p.register_stream("ras","split.ras")
    return p
def sst(p,y): 
    return aquakin.PlantSolution(t=jnp.zeros(1),state=y[None,:],plant=p,params=p.default_parameters())
