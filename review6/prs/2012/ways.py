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
print("--- each unit on adm1 (built, solved 1 d)")
for n,f in MK.items(): t(n,lambda:"built; "+str(np.asarray(P_(f(d)).solve((0.,1.)).state).shape))
print("--- ways round, a CSTR of 1000 m3")
u=MK["CSTRUnit"](a); 
def sw(): u=MK["CSTRUnit"](a); u.model=d; return P_(u).solve((0.,1.)).state.shape
t("unit.model swapped, then solved",sw)
def sw2():
    u=MK["CSTRUnit"](a); P=Plant("p",time_unit="d"); P.add_unit(u); P.add_influent("feed",a.influent({"SS":60.},Q=50.),to="u.in"); P.solve((0.,.1)); u.model=d; return P.to_spec().keys()
t("swapped after a solve, to_spec",sw2)
t("dataclasses.replace(model, species_phases={})",lambda:P_(MK["CSTRUnit"](dataclasses.replace(d,species_phases={}))).solve((0.,1.)).state.shape)
def ph_(): 
    m=copy.deepcopy(d); u=ADM1DigesterUnit("u",m,1000.,conditions=T); k=copy.deepcopy(u); return type(k).__name__
t("deepcopy of a digester",ph_)
src=yaml.safe_load(open(R+"/aquakin/models/adm1.yaml")); tmp=tempfile.mkdtemp(dir=".")
def file(n,y): p=f"{tmp}/{n}.yaml"; yaml.safe_dump(y,open(p,"w"),sort_keys=False); return load_model_from_file(p)
def renamed():
    y=copy.deepcopy(src); y["model"]["name"]="my_digester"; return file("ren",y)
def nophase():
    y=copy.deepcopy(src); y["model"]["name"]="old_adm1"; [s.pop("phase",None) for s in y["species"]]; return file("nop",y)
def sol():
    y=copy.deepcopy(src); [s.update(phase="soluble") for s in y["species"] if s["name"].startswith("S_gas")]; return file("sol",y)
def ext(): return file("ext",{"model":{"name":"mine","version":"1","description":"x","extends":"adm1"}}) 
def ext2(): return file("ext2",{"extends":"adm1","model":{"name":"mine","description":"x"}})
for n,f in (("renamed copy",renamed),("copy with no phase: at all",nophase),("copy with the gas called soluble",sol),("extends: adm1 (in model)",ext),("extends: adm1 (top)",ext2)): t(n,lambda:"solved "+str(P_(MK["CSTRUnit"](f())).solve((0.,1.)).state.shape))
t("parameter set / other volumes: V_liq by parameter",lambda:P_(MK["CSTRUnit"](d.with_parameters({"V_liq":1000.}) if hasattr(d,"with_parameters") else d)))
print("--- spec, catalogue, editor")
from aquakin.plant.catalog import check_unit,unit_kinds
from aquakin.plant.spec import check_spec
kinds=[k if isinstance(k,str) else k.get("kind") for k in unit_kinds()]; print(kinds)
t("check_unit cstr",lambda:check_unit("cstr","u",dict(model="adm1",volume=1000.,input_port_names=["in"],conditions=T))); t("check_unit digester",lambda:check_unit("digester","u",dict(model="adm1",volume=1000.)))
sp=P_(MK["ADM1DigesterUnit"](d)).to_spec(); s2=copy.deepcopy(sp); un=s2["units"]; k=[n for n in un if n=="u"][0]; un[k]=dict(kind="cstr",model="adm1",volume=1000.,input_port_names=["inlet"],conditions=T)
t("from_spec digester",lambda:Plant.from_spec(sp).solve((0.,1.)).state.shape); t("from_spec cstr",lambda:Plant.from_spec(s2)); t("check_spec cstr",lambda:check_spec(s2))
from aquakin.study import run_study
os.makedirs(tmp+"/pr/studies/s"); yaml.safe_dump(s2,open(tmp+"/pr/flowsheet.yaml","w"),sort_keys=False); yaml.safe_dump({"study":{"kind":"simulate","streams":["u"],"time":{"t_span":[0,1],"t_eval":[0,1]}}},open(tmp+"/pr/studies/s/study.yaml","w"))
t("a study on that flowsheet",lambda:run_study(tmp+"/pr/studies/s/study.yaml"))
print("--- outside plants (must run)")
CO=d.default_conditions(); C0=d.default_concentrations()
t("BatchReactor",lambda:float(BatchReactor(d,CO).solve(C0,(0.,1.)).C[-1].sum())); t("BiofilmReactor",lambda:BiofilmReactor(d,CO,n_layers=3,thickness=1e-3,area_per_volume=10.,diffusivity=1e-4,boundary_layer=1e-4).solve(C0,(0.,.01)).profile.shape); t("CFDReactor",lambda:CFDReactor(d).step(np.asarray(C0)[None],{"T":np.array([308.15])},.1).shape); t("DispersedFlow",lambda:DispersedFlowReactor(d,CO,AxialGeometry(length=10.,n_cells=4),1.,dispersion=1.).solve(C0,(0.,.1),inlet=C0).C.shape)
print("--- own digesters, own gas models")
class My(ADM1DigesterUnit): pass
t("subclass of ADM1DigesterUnit",lambda:P_(My("u",d,1000.,conditions=T)).solve((0.,1.)).state.shape)
class Keeps(CSTRUnit): keeps_model_headspace=True
t("own CSTR subclass that sets keeps_model_headspace",lambda:P_(Keeps("u",d,1000.,["in"],conditions=T)).solve((0.,1.)).state.shape)
toy=lambda ph:{"model":{"name":"toy","version":"1","description":"x"},"species":[{"name":"A","units":"g/m3","default_concentration":1.,"description":"A"},{"name":"N2_made","units":"g/m3","default_concentration":0.,"description":"cumulative gas",**({"phase":ph} if ph else {})}],"conditions":[{"name":"T","units":"K","default":293.15,"description":"T"}],"reactions":[{"name":"r","description":"r","rate":"k*[A]","parameters":{"k":{"value":1.,"units":"d-1"}},"stoichiometry":{"A":-1,"N2_made":1}}]}
for p in (None,"soluble","gas"): t(f"own model, a counter of gas made, phase {p}",lambda:CSTRUnit("u",file("toy",toy(p)),1000.,["in"],conditions=T) and "built")
t("same in ADM1DigesterUnit(gas_species=)",lambda:ADM1DigesterUnit("u",file("toy",toy("gas")),1000.,gas_species=("N2_made",),conditions=T) and "built"); t("renamed adm1 gas, default gas_species: silently wrong?",lambda:ADM1DigesterUnit("u",file("toy",toy("gas")),1000.,conditions=T) and "built")
for n in sorted(x[:-5] for x in os.listdir(R+"/aquakin/models") if x.endswith(".yaml")):
    m=load_model(n)
    if n!="adm1" and m.time_unit=="d" if hasattr(m,"time_unit") else True: 
        try: CSTRUnit("u",m,10.,["in"],conditions={k:float(v[0]) for k,v in m.default_conditions().fields.items()})
        except Exception as e: print("model",n,type(e).__name__,str(e)[:160])
for n in os.listdir(R+"/examples/plantwide/models"):
    if n.endswith(".yaml"): m=load_model_from_file(R+"/examples/plantwide/models/"+n); t("plantwide "+n,lambda:CSTRUnit("u",m,10.,["in"],conditions={k:float(v[0]) for k,v in m.default_conditions().fields.items()}) and "built")
shutil.rmtree(tmp)
