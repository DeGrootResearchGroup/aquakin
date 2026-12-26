from lib import *
from aquakin.study.study import load_study,_observations,_data_units,study_plant
@probe
def units_channels():
    "asm1 plant on hours: which channel headers convert"
    FL=FLOW.replace("decay: {source: models/decay.yaml}","asm1: {source: shipped}").replace("model: decay","model: asm1")
    d=project("u1","Q: 10.0, T: 288.15, composition: {SNH: 30.0}","h",flow=FL)
    ch=["SNH","TSS","COD","TKN","NOx","TN","TP","Q","T","BOD","TIN = [SNH]+[SNO]","TSS2 = TSS","half = 0.5*COD","halfQ = 0.5*Q"]
    ch=[c for c in ch if c not in("TP",)]
    hdr={"SNH":"kg/m3","TSS":"kg/m3","COD":"kg/m3","TKN":"kg/m3","NOx":"kg/m3","TN":"kg/m3","Q":"m3/d","T":"degC","BOD":"kg/m3","TIN":"kg/m3","TSS2":"kg/m3","half":"kg/m3","halfQ":"m3/d"}
    for c in ch:
        n=c.split(" =")[0]
        s=study(d,"x"+n,f"kind: calibrate\nfree: [asm1.muH]\nobservables: [{{stream: effluent, channels: ['{c}']}}]\ndata: data.csv\nsigma: 1",data=f"t [d],effluent.{n} [{hdr[n]}]\n1,24\n2,24\n")
        try:
            st=load_study(s); p=study_plant(s,st).build(); u=_data_units(st,p); t,o,_=_observations(s,st,p); print(n,u,t,o.ravel())
        except Exception as e: print(n,type(e).__name__,e)
