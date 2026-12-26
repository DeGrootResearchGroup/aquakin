from final import *
import final
b=tuned(COLD,7.9)
print("analytic O3",[ (d-.4)/(1+np.log(2)/540*168)**5 for d in (1,1.5,2,2.5)])
for q in (30.,200.):
    w=tuned({**COLD,"k_CO3_sink":q},7.9); show(f"CO3 sink {q}",lambda d:tis(w,7.9,d))
w=tuned({**COLD,"k_CO3_sink":1e9},7.9); show("carbonate radical route off",lambda d:tis(w,7.9,d))
w2=tuned({**COLD,"k_CO3_sink":1e9},6.8); print("  pH6.8 same k,Rct, route off",tis(w2,6.8,2.))
s=aquakin.TanksInSeries(m,cond(7.9),n_tanks=5,residence_time=840.,settings=aquakin.SolverSettings(rtol=1e-9)).steady_state(feed(1.6),params=b)
print("tight rtol",float(s.C_named("BrO3-")[0])*BRO3, "Br balance", sum(float(s.C_named(x)[0]) for x in ("Br-","HOBr","BrO2-","BrO3-"))/BRO)
s=aquakin.TanksInSeries(m,cond(7.9),n_tanks=60,residence_time=840.).steady_state(feed(1.6),params=b)
print("60 tanks (towards PFR)",float(s.C_named("O3")[0])*O3,float(s.C_named("BrO3-")[0])*BRO3)
r=aquakin.load_model("ozone_bromate")
for ct in (0.,CT_):
  for S in (4.75e4,):
    C=r.concentrations({"O3":1.6/O3,"Br-":BRO,"C_T":ct},base="zero")
    s=aquakin.TanksInSeries(r,r.default_conditions().with_(pH=7.9,OH_scavenging=S+(0 if ct else 2.5e4)),5,840.).steady_state(C)
    print("shipped as is, C_T",ct,float(s.C_named("O3")[0])*O3,float(s.C_named("BrO3-")[0])*BRO3)
# largest dose with bromate <10, <5
from scipy.optimize import brentq
for ph,h,rc in((7.9,540,2e-8),(6.8,540,2e-8),(6.8,1080,.8e-8)):
    w=tuned(COLD,ph,h,rc)
    print(ph,h,rc,[round(brentq(lambda d:tis(w,ph,d)[3]-L,.45,2.5,xtol=.005),2) for L in(5,10)])
