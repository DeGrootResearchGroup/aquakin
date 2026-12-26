"""Piotr's bio-P plant with and without 90 mg/L inorganic suspended solids (ISS).
ISS is carried in XMeOH (inert: kPRE = kRED = 0) AND in XTSS, so that the settler and every report see it."""
from plantlib import *
import json
def g(st,k): return float(st.C_named(k)[0])
def tune(iss, mode, y0, target=12.0, Qw=360.0, **kw):
    for _ in range(4):
        p=build(iss,mode,Qw=Qw,**kw); ss,sol,par=solve(p,mode,y0=y0); y0=ss.state
        srt=p.sludge_age(sol).SRT
        if abs(srt-target)<0.03: break
        Qw*= srt/target
    return p,ss,sol,Qw,y0
def report(p,ss,sol,Qw,iss):
    e,w,c,u=[sol.stream(s) for s in ("effluent","wastage","to_clar","underflow")]
    ev=p.evaluate(sol); m=p.sludge_age(sol); n=p.named_state(ss.state); qe,qw=float(e.Q[0]),float(w.Q[0])
    r={"Qw m3/d":Qw,"SRT system d":m.SRT,
       "SRT tanks only d":sum(n[t]["XTSS"]*v for t,v in zip(("anaer","anox","aer"),(1,2,5)))/(m.solids_wasted+m.solids_effluent),
       "MLSS aerobic":n["aer"]["XTSS"],"MLSS anaerobic":n["anaer"]["XTSS"],"MLSS anoxic":n["anox"]["XTSS"],"MLSS mean (evaluate)":m.mlss,
       "  of it clay":n["aer"]["XMeOH"],"  of it polyP salts":3.23*n["aer"]["XPP"],
       "waste conc g/m3":g(w,"XTSS"),"sludge wasted kgTSS/d":qw*g(w,"XTSS")/1e3,"  evaluate":ev.sludge["production"],
       "  of it clay kg/d":qw*g(w,"XMeOH")/1e3,"effluent TSS":g(e,"XTSS"),"  evaluate ":ev.effluent["TSS"]["mean"],"  of it clay ":g(e,"XMeOH"),
       "effluent TP":ev.effluent["TP"]["mean"],"effluent ortho-P":g(e,"SPO4"),"effluent NH4-N":g(e,"SNH4"),"effluent NO3-N":g(e,"SNO3"),
       "solids loading kg/m2/d":float(c.Q[0])*g(c,"XTSS")/1e3/AREA,
       "clarifier inventory kg":m.solids_inventory-sum(n[t]["XTSS"]*v for t,v in zip(("anaer","anox","aer"),(1,2,5)))}
    # does every TSS equal the sum of the parts incl. clay?
    r["max |XTSS - sum of parts|/XTSS"]=max(abs(float(aquakin.derived_TSS(s)[0])/g(s,"XTSS")-1) for s in (e,w,c,u))
    ci,co=Q*iss/1e3,(qe*g(e,"XMeOH")+qw*g(w,"XMeOH"))/1e3
    P=lambda s:g(s,"SPO4")+PF*.01*(g(s,"SF")+g(s,"XS"))+.01*g(s,"XI")+.02*(g(s,"XH")+g(s,"XPAO")+g(s,"XAUT"))+g(s,"XPP")
    print("clay in  %.2f = effluent %.2f + waste %.2f = %.2f kg/d"%(ci,qe*g(e,"XMeOH")/1e3,qw*g(w,"XMeOH")/1e3,co))
    print("P in %.2f kg/d; effluent %.2f + waste %.2f; effluent TP by hand %.3f"%(Q*6/1e3,qe*P(e)/1e3,qw*P(w)/1e3,P(e)))
    return r
if __name__=="__main__":
    f=model.influent(feed(ISS,"xmeoh"),Q=Q,T=T); c=dict(zip(model.species,[float(x) for x in f.C[0]]))
    cod=sum(c[k] for k in("SA","SI","SF","XI","XS")); tkn=c["SNH4"]+.01*20+.02*60+NF*(3+8.4); tp=c["SPO4"]+.6+PF*3.1
    print(f"feed check: COD {cod} TKN {tkn:.2f} TP {tp:.2f} TSS {c['XTSS']}  factors N {NF:.3f} P {PF:.3f}")
    a=tune(0.,"xmeoh",None); ra=report(*a[:4],0.)
    b=tune(ISS,"xmeoh",a[4],Qw=378.); rb=report(*b[:4],ISS)
    q=build(ISS,"xmeoh",Qw=a[3]); s=solve(q,"xmeoh",y0=b[4]); rc=report(q,s[0],s[1],a[3],ISS)
    print("%-32s %10s %10s %12s"%("","no clay","with clay","clay,same Qw"))
    for k in ra: print("%-32s %10.4g %10.4g %12.4g"%(k,ra[k],rb[k],rc[k]))
    print("effluent TSS <= 20:",rb["effluent TSS"]<=20," MLSS <= 4500:",max(rb["MLSS "+t] for t in("aerobic","anaerobic","anoxic"))<=4500)
