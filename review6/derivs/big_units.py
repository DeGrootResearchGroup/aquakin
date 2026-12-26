from harness import *; warnings.simplefilter("ignore")
from aquakin.plant import *
from aquakin.plant.interfaces import ASM1toADM1, ADM1toASM1
a=aquakin.load_model("asm1")
FEED={"SS":70.,"XS":200.,"XB_H":30.,"SNH":30.,"SND":7.,"XND":10.,"SALK":7.}
def ifas(law,**k):
    p=Plant("p",time_unit="d")
    p.add_unit(IFASUnit(name="i",model=a,input_port_names=["in"],volume=1000.,fill_fraction=.4,specific_surface_area=500.,biofilm_thickness=3e-4,n_layers=3,aeration=Aeration(kla=240.),conditions={"T":293.15},dynamic_thickness=True,biofilm_density=1e4,detachment_law=law,size_parameters=True,**k))
    p.add_influent("f",a.influent(FEED,Q=5000.),to="i.in"); return p,["asm1.muH","asm1.muA","asm1.KNH_A","asm1.Y_H","i.kla","i.volume","i.fill_fraction","i.specific_surface_area"]
def chain(ctl=False,heat=False):
    d=aquakin.load_model("adm1"); p=Plant("p",time_unit="d")
    if heat: p.set_temperature_model(HeatBalanceTemperature())
    p.add_unit(CSTRUnit(name="t",model=a,volume=2000.,input_port_names=["in","rej"],conditions={"T":293.15},aeration=Aeration(do_setpoint=2.) if ctl else Aeration(kla=120.)))
    p.add_unit(IdealClarifier("s",a,underflow_Q=2000.,capture_efficiency=.995))
    p.add_unit(SetpointSplitter("w",a,{"waste":60.},remainder_port="ras")) 
    p.add_unit(MixerUnit("mm",["a","b"],a))
    p.add_unit(ADM1DigesterUnit(name="d",model=d,volume=600.,conditions={"T":308.15}))
    p.add_unit(IdealThickener(name="dw",model=a,target_tss_percent=20.,tss_removal_percent=98.,nominal_underflow_fraction=.02))
    p.connect("t.out","s.inlet"); p.connect("s.underflow","w.in"); p.connect("w.ras","mm.a"); p.connect("dw.overflow","mm.b") ; p.connect("mm.out","t.rej")
    p.connect("w.waste","d",translator=ASM1toADM1(source_model=a,target_model=d)); p.connect("d","dw",translator=ADM1toASM1(source_model=d,target_model=a))
    p.add_influent("f",a.influent(FEED,Q=2500.,**({"T":288.15} if heat else {})),to="t.in")
    return p,["asm1.muH","asm1.i_XB","asm1.Y_H","adm1.k_m_ac","s.capture_efficiency","w.waste","s.underflow_Q","dw.target_tss_percent","dw.tss_removal_percent"]+(["t_aeration.setpoint","t_aeration.Kp"] if ctl else ["t.kla"])+(["f.T_offset"] if heat else [])
C={"ifas_quad":lambda:ifas("quadratic",detachment_rate=3000.),"ifas_bal":lambda:ifas("balance",matrix_diffusivity=1e-9,advection_scheme="limited"),"chain":chain,"chain_ctl_heat":lambda:chain(True,True)}
for k in (sys.argv[1:] or C):
    try:
        p,n=C[k](); ns=p.parameter_names(); miss=[x for x in n if x not in ns]; n=[x for x in n if x in ns]
        if miss: print("missing",miss,[x for x in ns if "asm1" not in x and "adm1" not in x][:40])
        if "ifas" in k: n=[x for x in n if x in ns]
        print(k,p._total_state_size)
        y0=p.solve((0.,2.)).state[-1]
        compare(p,n,(0.,1.),[.1,1.],y0=y0,label=k,routes=("fwd","rev"),rt=1e-7,verbose=True,hs=(3e-3,)*2 if "chain" in k else (1e-3,2e-4))
    except Exception as e:
        import traceback; print(k,"FAILED",type(e).__name__,str(e)[:400]); traceback.print_exc(limit=-2)
