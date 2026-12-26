import numpy as np
def k1(k,Tc,pH=7.,kwT=None,Ea=96e3):
    T=Tc+273.15; K=(kwT or Tc)+273.15; pk=4470.99/K-6.0875+.01706*K
    return k*np.exp(-Ea/8.314*(1/T-1/293.15))*9/31998*10**(2*(pH-pk))*60
def taus(x): r=4/.3; return [round(v/60,2) for v in (np.log(r)/x,(r-1)/x,3*(r**(1/3)-1)/x)]
k=2.0705e14
for l,a in {"20C":(k,20),"10C":(k,10),"10C Kw left at 20C":(k,10,7.,20),"20C pH6.9":(k,20,6.9),"20C pH7.1":(k,20,7.1),"20C lit k 9.66e14":(9.66e14,20),"20C k=1e14":(1e14,20)}.items(): print(l,taus(k1(*a)),"h PFR/CSTR/3")
for E in (86e3,106e3): print("10C Ea",E,taus(k1(k,10,Ea=E)))
