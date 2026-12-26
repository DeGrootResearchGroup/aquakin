import sys; sys.path.insert(0,'/opt/trial/hidden')
from asm1_ref import *
from scipy.optimize import brentq
ci=vec(SI=30,SS=100,XI=25,XS=125,SNH=40,SND=2,XND=5,SALK=8)
def f(t,C,srt,p,S):
    d=2*(ci-np.where(PART,0,C))-np.where(PART,C/srt,0)+rates(C,p)@S; d[I['SO']]=0; return d
y0=vec(SI=30,SS=2,XI=300,XS=50,XB_H=800,XB_A=60,XP=200,SO=2,SNH=2,SNO=30,SND=1,XND=3,SALK=2)
def ss(srt,T,y0=y0,tf=600):
    p=par(T);S=stoich(p); return solve_ivp(f,(0,tf),y0,method='BDF',args=(srt,p,S),rtol=1e-9,atol=1e-8,dense_output=True)
for T in (10,15,20):
    m=brentq(lambda s:ss(s,T,tf=1500).y[I['SNH'],-1]-10,1/(1/{10:4.996,15:2.997,20:1.798}[T])-.1,{10:4.996,15:2.997,20:1.798}[T]+.3,xtol=1e-3)
    r=ss(4,T,ss(8,T).y[:,-1],80); t=np.linspace(0,80,8001); a=r.sol(t)[I['SNH']]; k=np.argmax(a>10)
    print(T,'min SRT',round(m,3),'days to 10:',t[k] if a.max()>10 else ('never',a[-1].round(2)))
