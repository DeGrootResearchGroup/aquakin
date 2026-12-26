from plant_lib import *
try:
    from aquakin.plant import oxygen_saturation
except ImportError:
    from aquakin import oxygen_saturation
Van,Vaer=5400.,12600.
for T,srt in ((9.,20.),(21.,20.),(21.,12.)):
    p,s,sol,r=design_case(Van,Vaer,srt,T,balance=True); mb=r.pop("mb")
    print(T,srt,r)
    n=p.named_state(s.state)["aerobic1"]
    kla=list(r["sig"].values())[0]*1.024**(T-20)
    cs=9.09*float(oxygen_saturation(T+273.15)/oxygen_saturation(293.15)); otr=kla*(cs-n["SO"])*Vaer/1000
    c=mb["COD"]; print("Cs",cs,"kla",kla,"OTR hand",otr,"COD gas",c)
    WN=(r["WAS"]+0) ; no3f=0
