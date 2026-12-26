"""Coverage of the counted threshold for a switch time, closed form only (no aquakin): 2 or 1 channels, n times each, sigma estimated."""
import numpy as np; from scipy.optimize import minimize_scalar; from scipy.stats import t as T
def model(k,t0,to,on=.2):
    # A' = .1 - (.1+k+kla)A + 4 kla ; B' = kA - .1B
    def seg(A0,B0,kla,dt): a=.1+k+kla; As=(.1+4*kla)/a; A=As+(A0-As)*np.exp(-a*dt); c=(A0-As)*k/(.1-a); B=k*As/.1+(B0-k*As/.1-c)*np.exp(-.1*dt)+c*np.exp(-a*dt); return A,B
    b=to<=t0; A1,B1=seg(1.,0.,0.,np.minimum(to,t0)); Az,Bz=seg(1.,0.,0.,t0); A2,B2=seg(Az,Bz,on,np.maximum(to-t0,0)); return np.c_[np.where(b,A1,A2),np.where(b,B1,B2)]
def rise(N,used): nu=N-used; t=T.ppf(.975,nu); return .5*nu*(N/nu)*np.log1p(t*t/nu)
rng=np.random.default_rng(0)
for n in (6,10,15):
  for ch in (1,2):
    to=np.linspace(1,15,n); true=model(.1,7.3,to)[:,:ch]; thr=rise(n*ch,2); hit=0; M=400
    for _ in range(M):
        D=true+.02*rng.normal(size=true.shape); L=lambda k,t0:.5*n*np.log(((model(k,t0,to)[:,:ch]-D)**2).sum(0)).sum()
        P=lambda t0:minimize_scalar(lambda x:L(np.exp(x),t0),bounds=(-4,-1),method='bounded',options=dict(xatol=1e-7)).fun
        g=np.linspace(6.3,8.3,41); v=[P(x) for x in g]; i=int(np.argmin(v)); lo=minimize_scalar(P,bounds=(g[max(i-1,0)],g[min(i+1,40)]),method='bounded',options=dict(xatol=1e-6)).fun; hit+=P(7.3)-min(lo,min(v))<=thr
    print(n,'times',ch,'channel(s) threshold',round(thr,3),'coverage',hit/M,flush=True)
