from plant_lib import *
import sys
Van,Vaer=4500.,13500.
F=aquakin.InfluentFractions
ME=dict(muA=0.9*1.072**-11/0.3250, bA=0.17*1.029**-11/0.3250, KNH_A=0.7*1.053**-11, KOA=0.5)
z=aquakin.load_model("asm1",parameter_set="petersen_2002_zele"); 
print("zele",{k:(round(float(a),3)) for k,a in z.parameter_values().items()} if not callable(None) else 0) if False else None
base=dict(srt_target=20.,T=9.)
p,s,sol,b=design_case(Van,Vaer,**base); Qw=b["Qw"]; print("Qw",Qw)
cases={"base":{}, "summer 21C":dict(T=21.), "summer SRT10":dict(T=21.,srt_target=10.),
 "M&E nitrifiers":dict(over=ME), "muA -20%, bA x3":dict(over=dict(muA=0.64,bA=0.15)),
 "load +20% flow, same Qw":dict(Q=17400.,was=Qw), "load+20%, bad nitrifiers":dict(Q=17400.,was=Qw,over=dict(muA=0.64,bA=0.15)),
 "conc +20%, same Qw":dict(was=Qw,lab={k:v*(1.2 if k!="alkalinity" else 1.) for k,v in LAB.items()}),
 "DO 1":dict(do=1.0), "f_xu .20":dict(fractions=F(f_xu=0.20)), "ISS 80":dict(iss=80.), "T 7":dict(T=7.),
 "SRT 13":dict(srt_target=13.), "SRT 10":dict(srt_target=10.),"Rint 2":dict(Rint=2.0), "Rint 4":dict(Rint=4.0), "3 aer zones":dict(n_aer=3),
 "TKN 58":dict(lab={**LAB,"tkn":58.,"ammonia":41.}), "etag .4 kh 1.5":dict(over=dict(etag=0.4,kh=1.5)), "alk 180":dict(lab={**LAB,"alkalinity":180.})}
print("case | NH4 NO3 TN+1 alk MLSStot WAStot OTRkg SRT conv")
for k,c in cases.items():
    kw={**base,**c}
    try:
        p,s,sol,r=design_case(Van,Vaer,**kw)
        from aquakin.plant import oxygen_saturation as os_
        T=kw["T"]; cs=9.09*float(os_(T+273.15)/os_(293.15)); n=p.n_aer
        otr=sum(list(r["sig"].values())[i]*1.024**(T-20)*(cs-r["DO"][i])*Vaer/n/1000 for i in range(n))
        print(f"{k:26s}|",*(round(r[x],2) for x in("SNH","SNO","TN_tot","ALK","MLSS_tot","WAS_tot")),round(otr),round(r["SRT"],1),r["conv"],r["method"],[round(d,2) for d in r["DO"]],flush=True)
    except Exception as e: print(k,"FAIL",repr(e)[:300],flush=True)
