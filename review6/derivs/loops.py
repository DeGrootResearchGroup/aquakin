from harness import *
warnings.simplefilter("ignore")
from aquakin.plant import *
from aquakin.plant.mixer import *
from aquakin.plant import InfluentSeries, InfluentExpression
from tests.helpers import constant_feed
m=aquakin.load_model_from_file('/home/user/aquakin/tests/fixtures/simple_model.yaml')
T0={"T":293.15}
def tank(n,ports,V=100.,**k): return CSTRUnit(name=n,model=m,volume=V,input_port_names=ports,conditions=T0,**k)
def ratio():
    p=Plant("p",time_unit="s"); p.add_unit(tank("t",["in","rec"])); p.add_unit(RatioSplitter(name="s",model=m,output_port_ratios={"r":0.6,"o":0.4}))
    p.connect("t.out","s.in"); p.connect("s.r","t.rec"); return p,"t.in"
def ratio2():  # two tanks, ratio recycle to the first: compartments differ so flow matters
    p=Plant("p",time_unit="s"); p.add_unit(tank("t",["in","rec"])); p.add_unit(tank("t2",["in"],50.)); p.add_unit(RatioSplitter(name="s",model=m,output_port_ratios={"r":0.6,"o":0.4}))
    p.connect("t.out","t2.in"); p.connect("t2.out","s.in"); p.connect("s.r","t.rec"); return p,"t.in"
def clar():
    p=Plant("p",time_unit="s"); p.add_unit(tank("t",["in","rec"])); p.add_unit(IdealClarifier("c",m,underflow_Q=8.,capture_efficiency=.95,particulate_species=["B"]))
    p.add_unit(SetpointSplitter("w",m,{"waste":0.5},remainder_port="ras"))
    p.connect("t.out","c.inlet"); p.connect("c.underflow","w.in"); p.connect("w.ras","t.rec"); return p,"t.in"
def clar_ratio(): # waste fraction
    p=Plant("p",time_unit="s"); p.add_unit(tank("t",["in","rec"])); p.add_unit(IdealClarifier("c",m,underflow_Q=8.,capture_efficiency=.95,particulate_species=["B"]))
    p.add_unit(RatioSplitter(name="w",model=m,output_port_ratios={"waste":0.1,"ras":0.9}))
    p.connect("t.out","c.inlet"); p.connect("c.underflow","w.in"); p.connect("w.ras","t.rec"); return p,"t.in"
def stateless(): # mixer -> clarifier -> underflow back to mixer; overflow to a tank
    p=Plant("p",time_unit="s"); p.add_unit(MixerUnit("m",["in","rec"],m)); p.add_unit(IdealClarifier("c",m,underflow_Q=8.,capture_efficiency=.9,particulate_species=["B"]))
    p.add_unit(RatioSplitter(name="w",model=m,output_port_ratios={"waste":0.1,"ras":0.9})); p.add_unit(tank("t",["in"]))
    p.connect("m.out","c.inlet"); p.connect("c.underflow","w.in"); p.connect("w.ras","m.rec"); p.connect("c.overflow","t.in"); return p,"m.in"
def thick():
    p=Plant("p",time_unit="s"); p.add_unit(tank("t",["in","rec"]))
    p.add_unit(SetpointSplitter("w",m,{"waste":2.0},remainder_port="eff"))
    p.add_unit(IdealThickener("th",m,settling_species=("B",),tss_species=("B",),tss_factor=1.,target_tss_percent=0.0005,tss_removal_percent=98.))
    p.add_unit(StorageTank("st",m,volume=50.,level_setpoint=20.,level_gain=.5,output_flow_bias=1.8))
    p.connect("t.out","w.in"); p.connect("w.waste","th.inlet"); p.connect("th."+p.units["th"].output_ports[1],"st.in"); p.connect("st.out","t.rec"); return p,"t.in"
def prim():
    p=Plant("p",time_unit="s"); p.add_unit(PrimaryClarifier(name="pr",model=m,settling_species=("B",),volume=10*2*86400.,f_PS=.2,f_corr=.65,f_X=.85)); p.add_unit(MixerUnit("m",["in","rec"],m))
    p.add_unit(tank("t",["in"])); p.add_unit(RatioSplitter(name="w",model=m,output_port_ratios={"back":0.5,"o":0.5}))
    print(p.units["pr"].output_ports)
    p.connect("m.out","pr."+p.units["pr"].input_ports[0]); a,b=p.units["pr"].output_ports
    p.connect("pr."+a,"t.in"); p.connect("pr."+b,"w.in"); p.connect("w.back","m.rec"); return p,"m.in"
def ctrlpump():
    p=Plant("p",time_unit="s"); p.add_unit(tank("t",["in","rec"])); p.add_unit(tank("t2",["in"],50.))
    p.add_unit(ExpressionController("ctl",model=m,signal_name="q",law="clip(b + Kp*([A]-sp), 0, 40)",constants={"b":5.,"Kp":30.,"sp":0.4}))
    p.add_unit(SetpointSplitter("s",m,{},remainder_port="o",flow_signals={"r":"q"}))
    p.connect("t.out","t2.in"); p.connect("t2.out","s.in"); p.connect("s.r","t.rec"); p.connect("t2.out","ctl.measured"); return p,"t.in"
def dosectl():
    p=Plant("p",time_unit="s"); p.add_unit(tank("t",["in","rec"])); p.add_unit(DosingUnit("d",Reagent.from_species(m,A=5.),flow_signal="q"))
    p.add_unit(ExpressionController("ctl",model=m,signal_name="q",law="clip(b + Kp*(sp-[A]), 0, 40)",constants={"b":1.,"Kp":3.,"sp":0.6}))
    p.add_unit(SetpointSplitter("s",m,{"r":6.},remainder_port="o"))
    p.connect("t.out","d.in"); p.connect("d.out","s.in"); p.connect("s.r","t.rec"); p.connect("t.out","ctl.measured"); return p,"t.in"
def mbr():
    p=Plant("p",time_unit="s"); p.add_unit(tank("t",["in","rec"])); p.add_unit(MBRUnit(name="mb",model=m,conditions=T0,particulate_species=["B"],initial_fouling=.3,volume=60.,waste_flow=1.,rejection=.98,membrane_area=5.,fouling_rate=.1,fouling_relax=.05))
    p.connect("t.out","mb.feed"); print(p.units["mb"].output_ports); p.connect("mb."+p.units["mb"].output_ports[1],"t.rec"); return p,"t.in"
P={f.__name__:f for f in (ratio,ratio2,clar,clar_ratio,stateless,thick,prim,ctrlpump,dosectl,mbr)}
if __name__=="__main__":
    for k in (sys.argv[1:] or P):
        for feed in ("vary",):
            try:
                p,to=P[k]()
                inf=constant_feed(m,Q=10.,C=(1.,.2)) if feed=="const" else InfluentExpression(m,Q="Q0*(1+Am*sin(0.7*t))",composition={"A":"A0*(1+0.3*cos(t))","B":0.2},constants={"Q0":10.,"Am":.3,"A0":1.})
                p.add_influent("feed",inf,to=to)
                nm=[n for n in p.parameter_names() if not n.endswith(".T")]
                compare(p,nm,(0.,12.),[0.,3.,12.],label=k+"/"+feed,routes=("fwd","rev"))
            except Exception as e:
                import traceback; print(k,feed,"FAILED",type(e).__name__,str(e)[:300]); traceback.print_exc(limit=-2)
