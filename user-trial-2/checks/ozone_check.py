import numpy as np
from scipy.optimize import fsolve
from scipy.integrate import solve_ivp
# species O3 Br HOBr BrO2 BrO3 OH CO3r ; independent transcription
def rhs(c,CT,scav,pH,kO3,kmk,sink,sh=1.,shipped=False,pK=8.9):
    O,B,H,X,A,R,C=c; h=10**-pH
    f=1/(1+h/10**-pK); a2=h*10**-6.3/(h*h+h*10**-6.3+10**-16.6); a3=10**-16.6/(h*h+h*10**-6.3+10**-16.6)
    r1=160*sh*O*B; r2=100*sh*O*H*f; r3=330*sh*O*H*f; r4=1e5*sh*O*X
    r5=1.1e9*R*B; r6=(2e9*(1-f)+4.5e9*f)*R*H; r7=scav*R; r8=(8.5e6*a2+3.9e8*a3)*CT*R
    r9=4.3e7*C*H*f; r10=1.1e8*C*X; r11=sink*C
    i=175/3*O*10**(pH-14)
    dO=-(3*i if shipped else kO3*O); dR=2*i if shipped else kmk*O
    return np.array([dO-r1-r2-r3-r4,-r1+r3-r5,r1-r2-r3+r5-.5*r6-.5*r9,r2-r4+.5*r6+.5*r9-.5*r10,r4+.5*r10,dR-r5-r6-r7-r8,r8-r9-r10-r11])
S=np.array([1e-5,1e-6,1e-7,1e-9,1e-7,1e-13,1e-10])
def tis(c0,tau,n,**k):
    c=c0; out=[]
    for i in range(n):
        s=solve_ivp(lambda t,y:rhs(y*S,**k)/S+(c0i-y*S)/S/tau if 0 else (rhs(y*S,**k)+(c-y*S)/tau)/S,(0,3e5),c/S,method='BDF',rtol=1e-9,atol=1e-12)
        c=s.y[:,-1]*S; out.append(c)
    return out
def bat(c0,T,**k):
    s=solve_ivp(lambda t,y:rhs(y*S,**k)/S,(0,T),c0/S,method='BDF',rtol=1e-9,atol=1e-12,dense_output=True); return s
h=10**-7.9;d=h*h+h*10**-6.3+10**-16.6; CT=140/50e3/((h*10**-6.3+2*10**-16.6)/d)
sh=np.exp(-37e3/8.314*(1/285.15-1/293.15))
def tune(pH,sink,sh,pK,hl=540.,rct=2e-8):
    k,m=np.log(2)/hl,1.5e-3
    for _ in range(7):
        s=bat(np.array([1.6/47998,110/79.904e6,0,0,0,0,0]),540,CT=CT,scav=47500,pH=pH,kO3=k,kmk=m,sink=sink,sh=sh,pK=pK)
        y=s.sol(np.linspace(0,540,10))*S[:,None]; k+=np.log(2)/hl-np.log(y[0,0]/y[0,-1])/540; m*=rct/np.mean(y[5,1:]/y[0,1:])
    return k,m
for lab,pH,sink,shh,pK in (('base',7.9,76,sh,8.9),('nosink',7.9,0,sh,8.9),('pH6.8',6.8,76,sh,8.9)):
    k,m=tune(pH,sink,shh,pK)
    for D in ((1,1.5,2,2.5) if lab=='base' else (2,)):
        c0=np.array([(D-.4)/47998,110/79.904e6,0,0,0,0,0]); kw=dict(CT=CT,scav=47500,pH=pH,kO3=k,kmk=m,sink=sink,sh=shh,pK=pK)
        o=tis(c0,168.,5,**kw); p=bat(c0,840,**kw).y[:,-1]*S
        print(lab,D,'O3 %.3f CT %.2f BrO3 %.2f | pfr O3 %.3f BrO3 %.2f'%(o[-1][0]*47998,sum(x[0] for x in o)*47998*2.8,o[-1][4]*127.9e6,p[0]*47998,p[4]*127.9e6))
s=bat(np.array([1e-4,1e-6,0,0,0,0,0]),600,CT=0,scav=5e4,pH=8.,kO3=0,kmk=0,sink=0,shipped=True,pK=8.8); print('front page',s.y[4,-1]*S[4])
