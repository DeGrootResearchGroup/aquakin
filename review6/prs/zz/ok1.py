"""Reasonable inputs: does each still build / solve? One line each; compare the trees."""
import warnings; warnings.simplefilter("ignore")
import os,sys,time,dataclasses,numpy as np,jax,jax.numpy as jnp,aquakin
from aquakin import *; from aquakin.plant import *
from aquakin.plant.disinfection import *; 
TREE=os.environ["TREE"]; print(aquakin.__file__); a=load_model("asm1"); FEED={"SI":30.,"SS":60.,"XS":100.,"XB_H":30.,"SNH":30.,"SALK":7.}
def t(lab,f):
    try: r=f(); r=("" if r is None else str(r)[:110]); print(f"{lab:66s} ok {r}",flush=True)
    except Exception as e: print(f"{lab:66s} {type(e).__name__}: {str(e)[:210]}",flush=True)
def tank(aer=None,feed=None,T=288.15,unit="d",**k):
    P=Plant("p",time_unit=unit); P.add_unit(CSTRUnit("tank",a,1000.,["in"],conditions={"T":T},aeration=aer,**k)); P.add_influent("feed",feed if feed is not None else a.influent(FEED,Q=1000.),to="tank.in"); P.register_stream("effluent","tank.out"); return P
def so(P,**k): 
    s=P.solve((0.,.05),**k); return f"{float(np.asarray(s.state)[-1].sum()):.8g}"
for lab,ae in (("kla 0",dict(kla=0.)),("kla int",dict(kla=100)),("kla numpy",dict(kla=np.float64(100.))),("kla jnp",dict(kla=jnp.asarray(100.))),("alpha 1.2 beta 1.05",dict(kla=100.,alpha=1.2,beta=1.05)),("alpha 0",dict(kla=100.,alpha=0.)),("alpha jnp",dict(kla=100.,alpha=jnp.asarray(.6))),("alpha array(1,)",dict(kla=100.,alpha=np.array([.6]))),
  ("ref_T 273.15",dict(kla=100.,ref_T=273.15,temperature_correction=True)),("ref_T 278 K",dict(kla=100.,ref_T=278.)),("DO setpoint 12 above saturation",dict(do_setpoint=12.)),("DO setpoint 0",dict(do_setpoint=0.)),("do_sat 0",dict(kla=100.,do_sat=0.)),("do_sat jnp",dict(kla=100.,do_sat=jnp.asarray(8.))),("kla_min -0.0",dict(do_setpoint=2.,kla_min=-0.)),("kla_offset <0",dict(do_setpoint=2.,kla_offset=-10.)),("pressure_factor 0.8",dict(kla=10.,pressure_factor=.8))):
    t("aeration "+lab,lambda:so(tank(Aeration(**ae))))
tt=jnp.array([0.,1.,2.]); C0=np.asarray(a.concentrations(FEED,base="zero"))
def ser(ch,Q=1000.): 
    C=np.tile(C0,(3,1)); ch(C); return InfluentSeries(t=tt,Q=jnp.full(3,Q),C=jnp.asarray(C),model=a)
def s(i,v): return lambda C:C.__setitem__(i,v)
for lab,ch in (("-1e-17",s((1,1),-1e-17)),("-0.0",s((1,1),-0.)),("SO column of 1e-9 with -5e-8",s((slice(None),7),np.array([1e-9,-5e-8,0]))),("SNO -1e-5 (loose solve)",s((1,8),-1e-5)),("SO -3e-4 undershoot at rtol 1e-4",s((1,7),-3e-4)),("SALK -0.5 (acid stream)",s((1,12),-.5)),("nan in one sample",s((1,1),np.nan)),("all zero",s((slice(None),slice(None)),0.))):
    t("influent series "+lab,lambda:so(tank(feed=ser(ch))))
t("influent Q 0",lambda:so(tank(feed=a.influent(FEED,Q=0.)))); t("influent ints",lambda:so(tank(feed=a.influent({k:int(v) for k,v in FEED.items()},Q=1000))))
for lab,Q,comp in (("sinusoid touching zero","1000*(1+sin(2*pi*t))",{}),("sin^2","1000*sin(2*pi*t)**2",{}),("abs","1000*abs(sin(2*pi*t))",{}),("max(0,..)","max(0,100+150*sin(2*pi*t))",{}),("negative only after the span","1000*(1-t)",{}),("negative only before t0","1000*t",{}),("SNH pattern to 0","1000",{"SNH":"30-30*cos(2*pi*t)"}),("SALK pattern below 0","1000",{"SALK":"1+2*sin(2*pi*t)"}),("square root","1000*sqrt(abs(t-0.5))",{}),("log spike","1000+log(t+1e-9)",{}),("nan at t=0: sin(t)/t","1000*sin(t)/t",{})):
    t("pattern "+lab,lambda:so(tank(feed=InfluentExpression(a,Q=Q,composition=FEED|comp,time_unit="d"))))
M=dict(total_cod=400.,tkn=40.,ammonia=28.,alkalinity=300.)
for lab,k in (("plain",{}),("filtered = total",dict(filtered_cod=400.)),("filtered 0.95 of total",dict(filtered_cod=380.)),("filtered 0.15 (primary-rich)",dict(filtered_cod=60.)),("filtered 0.2",dict(filtered_cod=80.)),("filtered = flocculated",dict(filtered_cod=120.,flocculated_filtered_cod=120.)),("arrays",dict(filtered_cod=np.array([100.,150.]),flow=np.array([1.,2.]),total_cod=np.array([400.,420.]),t=np.array([0.,1.]))),("zero COD",dict(total_cod=0.,tkn=0.,ammonia=0.)),("rounded: floc 80.81 filtered 80.8",dict(filtered_cod=80.8,flocculated_filtered_cod=80.81))):
    t("characterize "+lab,lambda:np.round(np.asarray(characterize_influent(a,**({"flow":1000.}|M|k)).C)[0,:4],3))
for lab,f in (("StorageTank empty",lambda:StorageTank("s",a,100.,output_flow=10.,initial_fraction=0.)),("StorageTank full",lambda:StorageTank("s",a,100.,output_flow=10.,initial_fraction=1.)),("StorageTank full jnp",lambda:StorageTank("s",a,100.,output_flow=jnp.asarray(10.),initial_fraction=jnp.asarray(.5))),("StorageTank level bias <0",lambda:StorageTank("s",a,100.,level_setpoint=50.,level_gain=2.,output_flow_bias=-10.)),
  ("IdealClarifier capture 0",lambda:IdealClarifier("c",a,underflow_Q=10.,capture_efficiency=0.)),("IdealClarifier capture 1 underflow 0",lambda:IdealClarifier("c",a,underflow_Q=0.,capture_efficiency=1.)),("MBR defaults waste 0",lambda:MBRUnit("m",a,100.,["in"],waste_flow=0.,conditions={"T":288.15})),("UV intensity array",lambda:UVUnit("u",a,10.,intensity=jnp.asarray(5.),d10=20.)),("UV d10 given uvt=uvt_ref",lambda:UVUnit("u",a,10.,5.,d10=20.,uvt=70.,uvt_ref=70.)),("UV uvt fraction",lambda:UVUnit("u",a,10.,5.,d10=20.,uvt=.5,uvt_ref=.7)),
  ("Chlorine dose 0",lambda:ChlorineContactUnit("c",a,10.,0.,ct_per_log=1.)),("Primary f_PS small",lambda:PrimaryClarifier("p",a,volume=900.,f_PS=1e-6)),("Takacs defaults",lambda:TakacsClarifier("t",a,area=1500.,height=4.,underflow_Q=1000.)),("Takacs v0 0",lambda:TakacsClarifier("t",a,area=1500.,height=4.,underflow_Q=1000.,settling_params={"v0":0.,"v0_max":250.,"rh":.000576,"rp":.00286,"fns":.00228})),
  ("Dosing flow 0",lambda:DosingUnit("d",Reagent.from_species(a,SS=4e5),flow=0.)),("Thickener removal 100",lambda:IdealThickener("t",a,tss_removal_percent=100.)),("delay init 0",lambda:HydraulicDelayUnit("d",a,tau=.01)),("AerationSystem eff 1",lambda:AerationSystem(depth=4.5,blower_efficiency=1.)),("InterfaceSettling v 0",lambda:InterfaceSettling(0.,200.)),("IFAS",lambda:IFASUnit("i",a,volume=1000.,input_port_names=["in"],specific_surface_area=500.,fill_fraction=.4,biofilm_thickness=4e-4,diffusivity=jnp.full(13,1e-4),conditions={"T":293.15})),("IFAS fill 0",lambda:IFASUnit("i",a,volume=1000.,input_port_names=["in"],specific_surface_area=500.,fill_fraction=0.,biofilm_thickness=4e-4,conditions={"T":293.15}))):
    t("unit "+lab,lambda:(f(),None)[1])
