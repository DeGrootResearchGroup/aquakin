import sys,warnings,dataclasses; sys.path.insert(0,"../2123"); sys.path.append("/tmp/claude-0/s/258095737608/scratchpad/pr/lfg")
import aquakin,jax,jax.numpy as jnp,numpy as np
from aquakin import IntegratorConfig,Aeration,CSTRUnit
import aquakin.plant as ap
from aquakin.plant import *
from aquakin.plant.catalog import build_unit,load_model_file
from aquakin.plant.units import DeclaredStateUnit
from aquakin.plant.coupling import CouplingAware,CouplingPattern
from aquakin.plant.state_layout import StateLayout,species_block
from tests.catalog_cases import BUILDABLE,MODEL_FILES
a=aquakin.load_model("asm1"); L=30.0
F0=dict(SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,XB_A=1.,SNH=31.56,SND=6.95,XND=10.59,SALK=7.)
def feed(Q=1000.,m=a,c=F0): return InfluentSeries.constant(m,c,Q=Q)
def line(n=4,mix=("f","r"),V=300.,kla=120.,sig=None,unit="d"):
    p=Plant("p",time_unit=unit); p.add_unit(MixerUnit("mix",list(mix),a))
    for i in range(n): p.add_unit(CSTRUnit(f"t{i}",a,volume=V,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(kla_signal=sig) if sig and i==n-1 else Aeration(kla=kla)))
    p.connect("mix","t0"); [p.connect(f"t{i}",f"t{i+1}") for i in range(n-1)]; return p
P={}; WHERE={}
def reg(f): P[f.__name__]=f; return f
def pump(p,name,law,src,dst,rest=None):
    p.add_unit(SetpointSplitter(name,a,{"on":law},remainder_port="out")); p.connect(src,name); p.connect(f"{name}.on",dst)
    if rest: p.connect(f"{name}.out",rest)
def recv(kind,loop):
    def f():
        models={k:load_model_file(v) for k,v in MODEL_FILES.items()}; s=dict(BUILDABLE[kind])
        if kind=="clarifier": s["underflow_Q"]=100.
        if kind=="storage": s.update(volume=1000.,output_flow=100.)
        if kind=="sbr": s.update(feed="continuous",full_volume=1e6); s.pop("feed_flow")
        if kind=="delay": s["tau"]=.5
        u=build_unit(kind,"late",s,models=models); p=line(4,("f","r") if loop else ("f",)); p.add_influent("f",feed(),to="mix.f"); p.add_unit(u); port,=u.input_ports; pump(p,"pump",f"300*step(t-{L})","t3",f"late.{port}")
        if loop: p.connect(f"late.{u.output_ports[0]}","mix.r")
        return p,"late"
    f.__name__=f"{kind}{'_loop' if loop else ''}"; return reg(f)
for k in ("cstr","storage","clarifier","primary_clarifier","mbr","ifas","sbr","delay"):
    recv(k,False); recv(k,True)
@reg
def recycle():
    p=line(); p.add_influent("f",feed(),to="mix.f"); pump(p,"pump",f"2000*step(t-{L})","t3","mix.r"); return p,"t0"
@reg
def stop_start():
    p=line(); p.add_influent("f",feed(),to="mix.f"); pump(p,"pump","600*(step(t-14)-step(t-20)+step(t-30))","t3","mix.r"); return p,"t0"
@reg
def overflow():
    p=line(4,("f",)); p.add_influent("f",feed(),to="mix.f"); p.add_unit(StorageTank("st",a,volume=2000.,output_flow=0.,initial_fraction=.1)); pump(p,"pump","60","t3","st.in"); p.add_unit(CSTRUnit("by",a,volume=100.,input_port_names=["in"],conditions={"T":293.15})); p.connect("st.bypass","by"); return p,"by"
@reg
def threshold_bypass():
    p=line(4,("f",)); p.add_unit(ThresholdSplitter("thr",a,threshold=1500.,threshold_port="under",remainder_port="over")); p.add_influent("f",InfluentSeries(t=np.array([0,L,L+.5,90.]),Q=np.array([1000.,1000,2500,2500]),C=np.array([[F0.get(s,0) for s in a.species]]*4),model=a),to="thr")
    p.add_unit(CSTRUnit("by",a,volume=200.,input_port_names=["in"],conditions={"T":293.15})); p.connect("thr.under","mix.f"); p.connect("thr.over","by"); return p,"by"
@reg
def dead_inlet():
    p=line(3,("f",)); p.add_unit(CSTRUnit("j",a,volume=300.,input_port_names=["in","dead","third"],conditions={"T":293.15})); p.add_influent("f",feed(),to="mix.f"); p.connect("t2","j.in")
    p.add_influent("g",InfluentSeries(t=np.array([0,L,L+1,90.]),Q=np.array([0.,0,500,500]),C=np.array([[2*F0.get(s,0) for s in a.species]]*4),model=a),to="q0.in") if 0 else None
    p.add_unit(CSTRUnit("side",a,volume=100.,input_port_names=["in"],conditions={"T":293.15})); p.add_influent("g",feed(50.),to="side.in"); p.connect("side","pump0") if 0 else None
    pump(p,"pump",f"40*step(t-{L})","side","j.dead"); p.add_influent("h",InfluentSeries(t=np.array([0,L,L+1,90.]),Q=np.array([0.,0,500,500]),C=np.array([[2*F0.get(s,0) for s in a.species]]*4),model=a),to="j.third"); return p,"j"
@reg
def zero_influent():
    p=line(4); p.add_influent("f",InfluentSeries(t=np.array([0,L,L+1,90.]),Q=np.array([0.,0,1000,1000]),C=np.array([[0.]*len(a.species)]*2+[[F0.get(s,0) for s in a.species]]*2),model=a),to="mix.f"); pump(p,"pump","200*step(t-31)","t3","mix.r"); return p,"t3"
@reg
def nested():
    p=line(4,("f","ir","ras")); p.add_influent("f",feed(),to="mix.f"); p.add_unit(TakacsClarifier("cl",a,area=150.,height=4.,underflow_Q=800.)); pump(p,"ir",f"2500*step(t-{L})","t3","mix.ir","cl"); pump(p,"was",f"40*step(t-{L}+1)","cl.underflow","dig.in" if 0 else "wt.in") if 0 else None
    p.add_unit(CSTRUnit("wt",a,volume=200.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(kla=60.))); pump(p,"was",f"40*step(t-29)","cl.underflow","wt.in","mix.ras"); return p,"wt"
@reg
def heat():
    p=line(4); p.add_influent("f",InfluentSeries(t=np.array([0,40.]),Q=np.array([1000.,1000]),C=np.array([[F0.get(s,0) for s in a.species]]*2),model=a,T=np.array([293.15,283.15])),to="mix.f"); pump(p,"pump",f"2000*step(t-{L})","t3","mix.r"); p.set_temperature_model(HeatBalanceTemperature()); return p,"t0"
@reg
def do_loop():
    p=line(4,("f","r"),sig="k"); p.add_influent("f",feed(),to="mix.f"); p.add_unit(PIController("pi",a,"SO",signal_name="k",setpoint=2.,Kp=25.,Ti=.1,Tt=.05,offset=60.,out_min=0.,out_max=360.)); p.connect("t3","pi.measured"); pump(p,"pump",f"800*step(t-{L})","t3","mix.r"); return p,"t3"
@reg
def far_signal():
    p=line(4); p.add_influent("f",feed(),to="mix.f"); p.add_unit(ExpressionController("law",model=a,signal_name="q",law=f"step(t-{L})*clip(900*[SNO]/(1+[SNO]),0,5000)")); p.connect("t1","law.measured"); p.add_unit(SetpointSplitter("pump",a,{},remainder_port="out",flow_signals={"on":"q"})); p.connect("t3","pump"); p.connect("pump.on","mix.r"); return p,"t0"
@reg
def own_flow_signal():
    "a pump on what the fed tank itself holds; late"
    p=line(3,("f",)); p.add_influent("f",feed(),to="mix.f"); p.add_unit(CSTRUnit("e",a,volume=300.,input_port_names=["in"],conditions={"T":293.15})); p.add_unit(ExpressionController("law",model=a,signal_name="q",law=f"step(t-{L})*clip(20*[XI]+100,0,900)")); p.connect("e","law.measured"); p.add_unit(SetpointSplitter("pump",a,{},remainder_port="out",flow_signals={"on":"q"})); p.connect("t2","pump"); p.connect("pump.on","e"); return p,"e"
@reg
def recorded_pump():
    p=line(4); p.add_influent("f",feed(),to="mix.f"); p.add_unit(RecordedSignal("log",signal_name="q",record=SignalRecord([0,L,L+.5,90],[0.,0,1500,1500]))); p.add_unit(SetpointSplitter("pump",a,{},remainder_port="out",flow_signals={"on":"q"})); p.connect("t3","pump"); p.connect("pump.on","mix.r"); return p,"t0"
@reg
def late_dose():
    p=line(4,("f",)); p.add_influent("f",feed(),to="mix.f"); p.add_unit(ExpressionController("law",model=a,signal_name="q",law=f"step(t-{L})*clip(.05*[SNO],0,5)")); p.connect("t0","law.measured"); p.add_unit(DosingUnit("d",Reagent.from_species(a,SS=4e5),flow_signal="q")); p.connect("t3","d"); p.add_unit(CSTRUnit("post",a,volume=200.,input_port_names=["in"],conditions={"T":293.15})); p.connect("d","post"); return p,"post"
@reg
def digester_loop():
    ad=aquakin.load_model("adm1"); p=line(3,("f","rej")); p.add_influent("f",feed(),to="mix.f"); p.add_unit(ADM1DigesterUnit("dig",ad,volume=1000.,conditions={"T":308.15})); p.add_unit(SetpointSplitter("pump",a,{"on":f"50*step(t-{L})"},remainder_port="out")); p.connect("t2","pump"); p.connect("pump.on","dig",translator=ASM1toADM1(a,ad)); p.connect("dig","mix.rej",translator=ADM1toASM1(ad,a)); return p,"dig"
# --- a user's own units -------------------------------------------------------
@dataclasses.dataclass
class Own(DeclaredStateUnit):
    "a tank with first-order loss of SS that depends on XI, no coupling_pattern"
    name:str; model:object; volume:float; clock:bool=False
    input_port="in"; 
    @property
    def input_ports(self): return ["in"]
    @property
    def output_ports(self): return ["out"]
    def state_layout(self): return StateLayout.of(species_block(self.model))
    def compartment_volumes(self,state,params): return {"liquid":jnp.asarray(self.volume)}
    def initial_state(self): return self.model.default_concentrations()
    def compute_outputs(self,t,state,inputs,params,signals): 
        s=inputs["in"]; return {"out":Stream(Q=s.Q,C=state,model=self.model,scalars=s.scalars)}
    def flow_outputs(self,inflows,*r): return {"out":inflows["in"]}
    def rhs(self,t,state,inputs,params,signals=None):
        s=inputs["in"]; i=self.model.species_index; d=s.Q/self.volume*(s.C-state); k=.1*(jnp.where(t>31.,1.,0.)*state[i["SNO"]] if self.clock else 1.)
        return d.at[i["SS"]].add(-k*state[i["SS"]]*state[i["XI"]]/(10+state[i["XI"]]))
class Honest(Own,CouplingAware):
    def coupling_pattern(self):
        n=self.model.n_species; S=np.eye(n,dtype=bool); i=self.model.species_index; S[i["SS"],i["XI"]]=True; S[i["SS"],i["SNO"]]|=self.clock; return CouplingPattern(S,np.eye(n,dtype=bool))
class Liar(Own,CouplingAware):
    def coupling_pattern(self): n=self.model.n_species; return CouplingPattern(np.eye(n,dtype=bool),np.eye(n,dtype=bool))
def own(cls,clock):
    def f():
        p=line(4); p.add_influent("f",feed(),to="mix.f"); p.add_unit(cls("own",a,200.,clock)); pump(p,"pump",f"500*step(t-{L})","t3","own.in"); p.connect("own","mix.r"); return p,"own"
    f.__name__=f"own_{cls.__name__}{'_clock' if clock else ''}"; reg(f)
for c in (Own,Honest,Liar):
    for k in (False,True): own(c,k)
def bsm2():
    from aquakin.plant.bsm import bsm2_asm1_model,bsm2_constant_influent,bsm2_parameters,bsm2_warm_start,build_bsm2,bsm2_wastage_schedule
    import inspect; m=bsm2_asm1_model(); s=bsm2_wastage_schedule(); s=type(s)(**{**{f.name:getattr(s,f.name) for f in dataclasses.fields(s) if f.init},**{k:v for k,v in dict(times=jnp.array([0.,L]),values=jnp.array([0.,450.])).items() if hasattr(s,k)}}); p=build_bsm2(m,aquakin.load_model("adm1"),wastage_schedule=s); p.add_influent("feed",bsm2_constant_influent(m)); return p,"digester"
P["bsm2"]=bsm2
def stateless(kind):
    def f():
        p=line(3); p.add_influent("f",feed(),to="mix.f"); u=IdealClarifier("sep",a,underflow_Q=80.) if kind=="ideal" else build_unit("thickener","sep",dict(BUILDABLE["thickener"]),models={k:load_model_file(v) for k,v in MODEL_FILES.items()})
        p.add_unit(u); pump(p,"pump",f"300*step(t-{L})","t2",f"sep.{u.input_ports[0]}"); o=u.output_ports; p.add_unit(CSTRUnit("sl",a,volume=200.,input_port_names=["in"],conditions={"T":293.15})); un=[x for x in o if "under" in x or "sludge" in x or "thick" in x]; un=un[0] if un else o[-1]; ov=[x for x in o if x!=un][0]; p.connect(f"sep.{un}","sl"); p.connect(f"sep.{ov}","mix.r"); return p,"sl"
    f.__name__=f"{kind}_sep"; reg(f)
stateless("ideal"); stateless("thickener")
@reg
def ratio():
    "a pump in proportion to a measured concentration ratio, two signals, one dead until late"
    p=line(4,("f","r")); p.add_influent("f",feed(),to="mix.f"); p.add_unit(ExpressionController("l1",model=a,signal_name="s1",law="clip([SNH]/([SNO]+1),0,10)")); p.connect("t2","l1.measured"); p.add_unit(ExpressionController("l2",model=a,signal_name="q",law=f"step(t-{L})*s1*100")); p.add_unit(SetpointSplitter("pump",a,{},remainder_port="out",flow_signals={"on":"q"})); p.connect("t3","pump"); p.connect("pump.on","mix.r"); return p,"t0"
