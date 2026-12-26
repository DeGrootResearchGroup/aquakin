import time,sys
from try1 import *
import numpy as np, jax
p=build(8.,20.)
help(p.parameter_values)
par=lambda SRT,T: p.parameter_values({"waste.was":500./SRT,"tank.T":T+273.15})
muA,bA=0.8,0.05
def hand_S(SRT,T,O=2.0):
    th=1.10757**(T-20); mu=muA*th*O/(.4+O); r=(1/SRT+bA*th)/mu
    return r/(1-r) if r<1 else np.inf
f=lambda ss,*k:[float(p.named_state(ss.state)["tank"][x]) for x in k]
warm=p.steady_state(par(15.,20.))
wash=p.state_from_named({"tank":{"XB_A":0.0,"SNH":37.}},base=warm.state)
seed=p.state_from_named({"tank":{"XB_A":0.01,"SNH":37.}},base=warm.state)
print("T SRT | from warm(S,XBA) | default | XBA=0 | tiny seed | hand S")
for T,L in ((10,(8,6,5.1,5,4.8,4.7,4.66,4.6,4.4)),(20,(5,2.5,1.9,1.8,1.7,1.68,1.66,1.6))):
  for s in L:
    t=time.time(); out=[]
    for y in (warm.state,None,wash,seed):
        ss=p.steady_state(par(s,T),y0=y); out.append((ss.converged,ss.method,ss.iterations,"%.1e"%ss.residual)+tuple(round(v,4) for v in f(ss,"SNH","XB_A","SO")))
    print(T,s,*out,"hand %.4f"%hand_S(s,T),"%.1fs"%(time.time()-t),sep="\n   " )
