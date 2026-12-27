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

src=yaml.safe_load(open(R+"/aquakin/models/adm1.yaml")); tmp=tempfile.mkdtemp(dir=".")
def file(n,y): p=f"{tmp}/{n}.yaml"; yaml.safe_dump(y,open(p,"w"),sort_keys=False); return load_model_from_file(p)
def sol(): y=copy.deepcopy(src); y["model"]["name"]="s_adm1"; [s.update(phase="soluble") for s in y["species"] if s["name"].startswith("S_gas")]; return file("sol",y)
def nop(): y=copy.deepcopy(src); y["model"]["name"]="o_adm1"; [s.pop("phase",None) for s in y["species"]]; [s.update(phase="soluble") for s in y["species"] if "gas" in s["name"]]; return file("nop",y)
m=sol(); t("gas states declared soluble, own feed",lambda:P_(MK["CSTRUnit"](m),m=m).solve((0.,1.)).state.shape)
u=MK["CSTRUnit"](a); P=Plant("p",time_unit="d"); P.add_unit(u); P.add_influent("feed",a.influent({"SS":60.},Q=50.),to="u.in"); P.solve((0.,.1)); u.model=d
t("swapped after a solve: solve",lambda:P.solve((0.,.1)).state.shape); t("swapped after a solve: check",lambda:str(P.check())[:80]); t("swapped after a solve: the spec it writes",lambda:Plant.from_spec(P.to_spec()))
toy=lambda nm,ph=None:{"model":{"name":"toy","version":"1","description":"x"},"species":[{"name":"A","units":"g/m3","default_concentration":1.,"description":"A"},{"name":nm,"units":"g/m3","default_concentration":0.,"description":"x",**({"phase":ph} if ph else {})}],"conditions":[{"name":"T","units":"K","default":293.15,"description":"T"}],"reactions":[{"name":"r","description":"r","rate":"k*[A]","parameters":{"k":{"value":1.,"units":"d-1"}},"stoichiometry":{"A":-1,nm:1}}]}
for n in ("S_gas_ch4","G_CO2","gas","S_gas","SN2_gas","biogas","S_gasoline","CH4_g","XN2"): m=file("toy",toy(n)); t(f"undeclared phase, species {n} -> {m.species_phases.get(n) if m.species_phases else None}",lambda:CSTRUnit("u",m,1000.,["in"],conditions=T) and "built")
print("--- C: methane against the plant's own COD balance at steady state, 1000 m3, 50 m3/d")
cod=np.zeros(d.n_species)
from aquakin.utils.composition import composition_table
ct=composition_table(d); 
for s_,c in ct.items(): cod[d.species_index[s_]]=c.get("COD",0.)
gi=[d.species_index[x] for x in ("S_gas_h2","S_gas_ch4","S_gas_co2")]
for n in ("CSTRUnit","MBRUnit","ADM1DigesterUnit"):
    def f():
        P=P_(MK[n](d)); y0=P.initial_state(); s=P.solve((0.,400.),t_eval=jnp.array([0.,300.,399.,400.])); g=P.digester_gas(s) if n else 0; st=P.stream(s,"u."+P.units["u"].output_ports[0]); Cin=np.array([fd.get(x,0.) for x in d.species])
        k=[v for v in ("methane_production","methane","CH4") if hasattr(g,v)]; liq=np.ones(d.n_species); liq[gi]=0
        out=[(p,P.stream(s,f"u.{p}")) for p in P.units["u"].output_ports]; codout=sum(float(z.Q[-1])*float(np.asarray(z.C[-1])*liq@cod) for _,z in out); right=(50.*float(Cin@cod)-codout)/4.
        return {v:np.round(np.asarray(getattr(g,v))[-1],2) for v in vars(g) if getattr(getattr(g,v),"ndim",0)==1 and v!="t"},"COD balance kg CH4/d (with H2):",round(right,2)
    t(n,f)
print("--- D: heating")
from aquakin import heating_energy
tt=np.linspace(0,1,2001); f_=35+10*np.sin(2*np.pi*tt); kW=lambda x:x*1000*4.186/86400*24
t("swinging feed",lambda:(float(heating_energy(tt,100.,f_,T_target_C=35.)),"RIGHT rho cp Q mean(max)",100*np.trapezoid(np.maximum(35-f_,0),tt)*1000*4.186/3600)); t("rho cp",lambda:[p for p in __import__("inspect").signature(heating_energy).parameters.values()])
for l,x in (("scalar T, scalar Q",(tt,100.,15.)),("array Q",(tt,np.full(2001,100.),15.)),("jnp",(jnp.asarray(tt),jnp.full(2001,100.),jnp.full(2001,15.))),("two points",(np.array([0.,1.]),np.array([100.,100.]),np.array([15.,55.]))),("warmer",(tt,100.,55.)),("equal",(tt,100.,35.)),("one time",(np.array([0.]),100.,15.))): t("heating "+l,lambda:float(heating_energy(*x,T_target_C=35.)))
t("jit/grad by T at the kink",lambda:float(jax.grad(lambda z:heating_energy(jnp.asarray(tt),100.,z*jnp.ones(2001),T_target_C=35.)*1.)(35.)))
def two(T1,T2,Tf):
    P=Plant("p",time_unit="d"); P.add_unit(ADM1DigesterUnit("d1",d,volume=1000.,conditions={"T":T1+273.15})); P.add_unit(ADM1DigesterUnit("d2",d,volume=1000.,conditions={"T":T2+273.15})); P.connect("d1","d2"); P.add_influent("feed",InfluentSeries.constant(d,fd,Q=178.,T=Tf+273.15),to="d1"); P.register_stream("effluent","d2.effluent"); s=P.solve((0.,.5),t_eval=jnp.linspace(0,.5,5)); return P.evaluate(s).digester
t("two in series 55 then 35, feed 15 (issue: 8301)",lambda:two(55.,35.,15.)); t("35 then 55",lambda:two(35.,55.,15.)); t("35 then 35.",lambda:two(35.,35.,15.)); t("feed 60",lambda:two(55.,35.,60.))
shutil.rmtree(tmp)
