import warnings; warnings.simplefilter("ignore")
import numpy as np, aquakin
from aquakin.plant.performance import check_limit
L=aquakin.Limit
t=np.linspace(0,10,1001); on=(t%2)<0.5; Q=np.where(on,100.,0.); tss=np.where(on,.1,2211.)
def r(f):
  try: x=f(); return "value %s passed %s"%(x.value,x.passed)
  except Exception as e: return type(e).__name__+": "+str(e)[:200]
for b,k in (("max",{}),("percentile",{"q":95}),("time_above",{"allowed":.05}),("mean",{})):
  print("SBR idle outlet",b,r(lambda:check_limit(t,Q,tss,L("out","TSS",30.,basis=b,**k))))
Q2=np.where(t<2,100.,0.); c2=np.where(t<2,50.,0.)
for b,k in (("max",{}),("percentile",{"q":75}),("time_above",{"allowed":.3})):
  print("bypass 2 in 10",b,r(lambda:check_limit(t,Q2,c2,L("out","TSS",30.,basis=b,**k))))
for b,k in (("max",{}),("time_above",{"allowed":.05}),("percentile",{"q":95})): print("never flows",b,r(lambda:check_limit(t,0*t,tss,L("out","TSS",30.,basis=b,**k))))
