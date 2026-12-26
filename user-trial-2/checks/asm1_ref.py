"""ASM1 written from Henze et al. 1987, numpy only; plants as CSTR chains with ideal/perfect separators."""
import numpy as np
from scipy.integrate import solve_ivp
N='SI SS XI XS XB_H XB_A XP SO SNO SNH SND XND SALK'.split(); I={n:i for i,n in enumerate(N)}
PART=np.array([n[0]=='X' for n in N])
D=dict(muH=6.,KS=20.,KOH=.2,KNO=.5,etag=.8,muA=.8,KNH=1.,KOA=.4,bH=.62,bA=.05,ka=.08,kh=3.,KX=.03,etah=.4,YH=.67,YA=.24,iXB=.086,iXP=.06,fP=.08)
TH=dict(muH=1.059224,muA=1.107568,bH=1.084473,bA=1.107568,ka=1.045640,kh=1.037137)
def par(Tc=20.,ref=20.,**k):
    p={**D,**k}; return {n:v*TH.get(n,1.)**(Tc-ref) for n,v in p.items()}
def stoich(p):
    S=np.zeros((8,13)); s=lambda r,**k:[S.__setitem__((r,I[n]),v) for n,v in k.items()]
    Y,A,x=p['YH'],p['YA'],p['iXB']
    s(0,SS=-1/Y,XB_H=1,SO=-(1-Y)/Y,SNH=-x,SALK=-x/14)
    s(1,SS=-1/Y,XB_H=1,SNO=-(1-Y)/(2.857142857*Y),SNH=-x,SALK=(1-Y)/(14*2.857142857*Y)-x/14)
    s(2,XB_A=1,SO=-(32/7-A)/A,SNO=1/A,SNH=-x-1/A,SALK=-x/14-1/(7*A))
    f=p['fP']
    s(3,XS=1-f,XB_H=-1,XP=f,XND=x-f*p['iXP']); s(4,XS=1-f,XB_A=-1,XP=f,XND=x-f*p['iXP'])
    s(5,SNH=1,SND=-1,SALK=1/14); s(6,SS=1,XS=-1); s(7,SND=1,XND=-1)
    return S
def rates(C,p):
    g=np.maximum(C,0); SS,XS,H,A,O,NO,NH,ND,XND=[g[I[n]] for n in 'SS XS XB_H XB_A SO SNO SNH SND XND'.split()]
    fo=O/(p['KOH']+O); an=p['KOH']/(p['KOH']+O)*NO/(p['KNO']+NO); ms=SS/(p['KS']+SS)
    r=XS/max(H,1e-9); hy=p['kh']*r/(p['KX']+r)*(fo+p['etah']*an)*H
    return np.array([p['muH']*ms*fo*H,p['muH']*ms*an*p['etag']*H,p['muA']*NH/(p['KNH']+NH)*O/(p['KOA']+O)*A,p['bH']*H,p['bA']*A,p['ka']*ND*H,hy,hy*XND/max(XS,1e-9)])
def otr_need(C,p,S): return -(rates(C,p)@S)[I['SO']]
def TSS(C): return .75*(C[I['XI']]+C[I['XS']]+C[I['XB_H']]+C[I['XB_A']]+C[I['XP']])
def TN(C,p): return C[I['SNO']]+TKN(C,p)
def TKN(C,p): return C[I['SNH']]+C[I['SND']]+C[I['XND']]+p['iXB']*(C[I['XB_H']]+C[I['XB_A']])+p['iXP']*(C[I['XI']]+C[I['XP']])
def COD(C): return sum(C[I[n]] for n in 'SI SS XI XS XB_H XB_A XP'.split())
class Plant:
    """tanks in series; returns to tank0 of ras Qr (from underflow Qr+Qw) and internal Qi from last tank.
    DO: per tank a fixed DO (None = no oxygen: SO reacts freely), or kla. fns=fraction of solids to effluent"""
    def __init__(s,V,Qr,Qw,Qi,p,do=None,kla=None,sat=9.,fns=0.):
        s.V,s.Qr,s.Qw,s.Qi,s.p,s.do,s.kla,s.sat,s.fns=np.array(V,float),Qr,Qw,Qi,p,do,kla,sat,fns; s.S=stoich(p)
    def split(s,X,Q):
        Qe=Q-s.Qw; Qf=Q+s.Qr
        eff=np.where(PART,X*s.fns*Qf/Qe,X); und=np.where(PART,X*(1-s.fns)*Qf/(s.Qr+s.Qw),X)
        return eff,und
    def rhs(s,t,y,inf):
        Q,Ci=inf(t); n=len(s.V); C=y.reshape(n,13); e,u=s.split(C[-1],Q)
        Qt=Q+s.Qr+s.Qi; c0=(Q*Ci+s.Qr*u+s.Qi*C[-1])/Qt; out=np.empty_like(C)
        for k in range(n):
            up=c0 if k==0 else C[k-1]; p=s.p
            out[k]=Qt/s.V[k]*(up-C[k])+rates(C[k],p)@s.S
            if s.do and s.do[k] is not None: out[k,I['SO']]=1e3*(s.do[k](t,C) if callable(s.do[k]) else s.do[k])-1e3*C[k,I['SO']]
            elif s.kla and s.kla[k]: out[k,I['SO']]+=s.kla[k]*(s.sat-C[k,I['SO']])
        return out.ravel()
    def run(s,inf,T,y0=None,t_eval=None,ms=1e-3):
        if y0 is None:
            Q,Ci=inf(0); c=Ci.copy(); c[[I['XI'],I['XS'],I['XB_H'],I['XB_A'],I['XP']]]=[1000,50,1500,100,500]; c[I['SO']]=1; y0=np.tile(c,len(s.V))
        r=solve_ivp(s.rhs,(0,T),y0,method='BDF',args=(inf,),t_eval=t_eval,rtol=1e-7,atol=1e-6,max_step=np.inf if T>60 else .02)
        assert r.success; return r
def vec(**k): c=np.zeros(13); [c.__setitem__(I[a],b) for a,b in k.items()]; return c
