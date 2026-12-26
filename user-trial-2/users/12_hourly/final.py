"""Three aeration strategies on the ten-day hourly record. Uses common.py (plant, units, influent),
s3.py (start-up + run) and s4.py (controllers, oxygen, blower). About 2 minutes."""
from s4 import *
print("UNIT CHECK: 1 MGD = %.1f m3/d; mean flow %.3f MGD = %.0f m3/d; basin %.0f m3; clarifier %.1f m2 x %.2f m; RAS %.0f, WAS %.1f m3/d; 61.5 F = %.2f K"
      %(MGD,load()[0].gpm.mean()*1440/1e6,load()[0].gpm.mean()*1440*GAL,V,AREA,H,QR,QW,F2K(61.5)))
rows={}
for n,a in (("constant air",constant()),("DO 1.5",dosp()),("ammonia-based",abac())):
    p,s,k,o,ev=score(n,a); e=s.stream("effluent"); x=np.asarray(e.C_named("SNH"))[::4]; so=np.asarray(s.C_named("basin","SO")); q=np.asarray(e.Q)[::4]
    hod=x.reshape(10,24).mean(0); D=pd.Timestamp("2026-10-28")+pd.Timedelta(hours=int(x.argmax()))
    rows[n]={"NH3 mean mg/L":x.mean(),"NH3 flow-wt mean":(x*q).sum()/q.sum(),"NH3 peak mg/L (hourly)":x.max(),"peak at":D.strftime("%m/%d %H:%M"),
      "average-day peak hour":int(hod.argmax()),"worst day flow-wt mean":max((a*b).sum()/b.sum() for a,b in zip(x.reshape(10,24),q.reshape(10,24))),
      "hours > 4":int((x>4).sum()),"O2 transferred lb/d":np.trapezoid(o,s.t)/float(s.t[-1])/LB,"blower kWh/d":ev.energy["aeration"],
      "air scfm mean":ev.energy["air_flow"]/1440*35.3147,"DO min":so.min(),"DO mean":so.mean(),"min alk mg/L CaCO3":50*float(np.asarray(s.C_named("basin","SALK")).min())}
print(pd.DataFrame(rows).to_string(float_format=lambda v:"%.2f"%v))
