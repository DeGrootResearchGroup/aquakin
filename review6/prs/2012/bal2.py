"""Ways to put adm1 in a unit that is not a digester; and uses that must stay allowed."""
import warnings; warnings.simplefilter("ignore")
import os,copy,tempfile,dataclasses,yaml,numpy as np,jax,jax.numpy as jnp,aquakin,shutil
from aquakin import *; from aquakin.plant import *; from aquakin.plant.settling import *
TREE=os.environ["TREE"]; print(aquakin.__file__); a=load_model("asm1"); d=load_model("adm1"); R=os.path.dirname(os.path.dirname(aquakin.__file__)); T={"T":308.15}
def t(l,f):
    try: print(f"{l:62s} ok {str(f())[:120]}",flush=True)
    except Exception as e: print(f"{l:62s} {type(e).__name__}: {str(e)[:260]}",flush=True)
fd={s:float(v) for s,v in zip(d.species,d.default_concentrations()) if not s.startswith("S_gas")}; fd["X_c"]=20.
def P_(u,to=None,m=d,Q=50.):
    P=Plant("p",time_unit="d"); P.add_unit(u); P.add_influent("feed",InfluentSeries.constant(m,fd,Q=Q),to=f"{u.name}.{to or u.input_ports[0]}"); return P
ph=[SBRPhase("fill",.2,feed=True),SBRPhase("react",.6),SBRPhase("decant",.2,decant=True)]
MK={"CSTRUnit":lambda m:CSTRUnit("u",m,1000.,["in"],conditions=T),"MBRUnit":lambda m:MBRUnit("u",m,volume=1000.,input_port="in",waste_flow=10.,conditions=T) if "input_port" in MBRUnit.__dataclass_fields__ else MBRUnit("u",m,1000.,conditions=T,waste_flow=10.),
"SBRUnit":lambda m:SBRUnit("u",m,ph,full_volume=1000.,feed_flow=None,decant_flow=250.,settling=InterfaceSettling(400.,200.),conditions=T,oxygen_species="S_h2",feed="continuous"),"IFASUnit":lambda m:IFASUnit("u",m,volume=1000.,input_port_names=["in"],specific_surface_area=500.,fill_fraction=.4,biofilm_thickness=4e-4,conditions=T),
"ADM1DigesterUnit":lambda m:ADM1DigesterUnit("u",m,volume=1000.,conditions=T),"HeadspaceDigester":lambda m:HeadspaceDigesterUnit("u",m,volume=1000.,headspace_volume=100.,conditions=T),
"PrimaryClarifier":lambda m:PrimaryClarifier("u",m,volume=100.,f_PS=.01),"StorageTank":lambda m:StorageTank("u",m,160.,output_flow=50.),"HydraulicDelay":lambda m:HydraulicDelayUnit("u",m,tau=.5,initial_flow=50.),"IdealClarifier":lambda m:IdealClarifier("u",m,underflow_Q=10.,particulate_species=["X_I","X_c"]),"IdealThickener":lambda m:IdealThickener("u",m,target_tss_percent=5.,tss_removal_percent=98.,tss_species=["X_I","X_c"],particulate_species=["X_I","X_c"]) if "tss_species" in IdealThickener.__dataclass_fields__ else IdealThickener("u",m,5.),
"Mixer":lambda m:MixerUnit("u",m,["in"]),"Splitter":lambda m:RatioSplitter("u",m,{"a":.5,"b":.5}),"Dosing":lambda m:DosingUnit("u",Reagent.from_species(m,S_IC=5.),flow=1.),"UVUnit":lambda m:UVUnit("u",m,10.,5.,d10=20.),"Chlorine":lambda m:ChlorineContactUnit("u",m,10.,5.,ct_per_log=1.)}

from aquakin.utils.composition import composition_table
cod=np.zeros(d.n_species)
for s_,c in composition_table(d).items(): cod[d.species_index[s_]]=c.get("COD",0.)
liq=np.array([0. if x.startswith("S_gas") else 1. for x in d.species]); Cin=np.array([fd.get(x,0.) for x in d.species])
for V in (200.,1000.,3400.):
  for n in ("CSTRUnit","MBRUnit","ADM1DigesterUnit"):
    def f():
        u=MK[n](d); u.volume=V; P=P_(u); s=P.solve((0.,1500.),t_eval=jnp.array([0.,1499.,1500.])); g=P.digester_gas(s); pa=P.default_parameters()
        out=[P.stream(s,f"u.{p}") for p in u.output_ports]; right=(50.*float(Cin@cod)-sum(float(z.Q[-1])*float(np.asarray(z.C[-1])*liq@cod) for z in out))/4.
        return f"V {V:g} reported {float(g.methane_production()):.1f}, ch4 series end {float(np.ravel(g.ch4)[-1]):.1f}, RIGHT (COD balance, incl. trace H2) {right:.1f}"
    t(n,f)
def two(T1,T2,Tf,mid=True):
    P=Plant("p",time_unit="d"); P.add_unit(MixerUnit("m",["in"],d) if 0 else StorageTank("m",d,100.,output_flow=178.)); P.add_unit(ADM1DigesterUnit("d1",d,volume=1000.,conditions={"T":T1+273.15})); P.add_unit(ADM1DigesterUnit("d2",d,volume=1000.,conditions={"T":T2+273.15})); P.connect("m","d1"); P.connect("d1","d2")
    P.add_influent("feed",InfluentSeries.constant(d,fd,Q=178.,**({} if Tf is None else {"T":Tf+273.15})),to="m"); P.register_stream("effluent","d2.effluent"); s=P.solve((0.,.5),t_eval=jnp.linspace(0,.5,5)); e=P.evaluate(s); return e.digester["heating"],"RIGHT",178*1000*4.186/3600*(max(0,T1-(15. if Tf is None else Tf))+max(0,T2-T1)),e.notes[-1][:60] if e.notes else ""
for q in ((55.,35.,15.),(35.,55.,15.),(35.,35.,15.),(55.,35.,60.),(35.,35.,None),(55.,35.,None)): t(f"series {q}",lambda:two(*q))
def swing(): 
    P=Plant("p",time_unit="d"); P.add_unit(IdealClarifier("m",d,underflow_Q=100.,particulate_species=["X_c"])); P.add_unit(ADM1DigesterUnit("d1",d,volume=1000.,conditions=T)); P.connect("m.underflow","d1"); tt=np.linspace(0,1,201); Tf=308.15+10*np.sin(2*np.pi*tt)
    P.add_influent("feed",InfluentSeries(t=jnp.asarray(tt),Q=jnp.full(201,178.),C=jnp.tile(jnp.asarray(Cin),(201,1)),model=d,T=jnp.asarray(Tf)),to="m"); P.register_stream("effluent","d1.effluent"); s=P.solve((0.,1.),t_eval=jnp.asarray(tt)); return P.evaluate(s).digester["heating"],"RIGHT",100*1000*4.186/3600*np.trapezoid(np.maximum(308.15-Tf,0),tt)
t("a feed swinging 25-45 C round 35",swing)
t("ActivatedSludgeTank zone",lambda:Plant("p").add_unit(ActivatedSludgeTank("b",d,zones=[TankZone("z",100.)],conditions=T))); t("MBBRUnit",lambda:MBBRUnit("u",d,volume=1000.,input_port_names=["in"],specific_surface_area=500.,fill_fraction=.4,biofilm_thickness=4e-4,conditions=T)); t("HeadspaceDigesterUnit",lambda:HeadspaceDigesterUnit("u",d,volume=1000.,conditions=T))
print("--- E")
import hashlib; h=lambda y:hashlib.sha256(np.asarray(y).tobytes()).hexdigest()[:12]

for lab,p in (("bsm2",R+"/aquakin/projects/bsm2/flowsheet.yaml"),("0.6.0 bsm2",R+"/tests/fixtures/bsm2_project_0_6_0/flowsheet.yaml"),("bsm1",R+"/aquakin/projects/bsm1/flowsheet.yaml")):
    def f():
        P=Plant.from_spec(p); s=P.solve((0.,.5),t_eval=jnp.linspace(0,.5,7)); e=P.evaluate(s,settings=EvaluationSettings(indices=True)); return h(s.state),{k:float(v) for k,v in e.digester.items()},[float(getattr(e,x)) for x in("eqi","oci") if getattr(e,x,None) is not None],hashlib.sha256(repr({k:v for k,v in vars(e).items() if isinstance(v,(dict,float,list))}).encode()).hexdigest()[:12]
    t(lab,f)
def core():
    m=load_model_from_file(R+"/examples/plantwide/models/plantwide_core.yaml"); u=HeadspaceDigesterUnit("u",m,volume=1000.,conditions={k:float(v[0]) for k,v in m.default_conditions().fields.items()}); P=Plant("p",time_unit="d"); P.add_unit(u); P.add_influent("f",InfluentSeries.constant(m,Q=50.),to="u."+u.input_ports[0]); s=P.solve((0.,2.)); return h(s.state),float(P.digester_gas(s).methane_production())
t("plantwide_core headspace digester",core)
