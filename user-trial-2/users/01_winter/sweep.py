from plant_lib import *
print("SRT fan V SRTaer | NH4 NO3 TN+1 alk MLSStot WAStot conv")
for srt in (12,15,18,21,24):
    for fan in (0.25,0.35):
        V=srt*3300/3.5; y=None
        p,s,sol,r=design_case(V*fan,V*(1-fan),srt,9.0)
        print(srt,fan,round(V),round(srt*(1-fan),1),"|",*(round(r[k],2) for k in("SNH","SNO","TN_tot","ALK","MLSS_tot","WAS_tot","an_SNO","SRT")),r["conv"],r["method"],flush=True)
