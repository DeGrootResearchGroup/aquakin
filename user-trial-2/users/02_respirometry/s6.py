from common import *
import pickle
mu,KS=np.load("mc_rate.npy").T; ic=pickle.load(open("mc_ic.pkl","rb")); S=ic["SS"].ravel();X=ic["XB_H"].ravel()
s0=.33*S;k=.33*KS;w0=.33/.67*X
q=lambda n,v:print(f"{n:10s} med {np.median(v):.3f} sd {np.std(v):.3f} 95% {np.percentile(v,2.5):.3f}-{np.percentile(v,97.5):.3f}")
print("data only");[q(*a) for a in (("muH",mu),("(1-Y)S0",s0),("(1-Y)KS",k),("KS/S0",k/s0),("(1-Y)X/Y",w0),("muH*w0/24",mu*w0/24),("(mu-b)",mu-.62))]
rng=np.random.default_rng(0)
for e in(.05,.15,.25):
    x=310*np.exp(e*rng.standard_normal(mu.size)); Y=x/(x+w0); print("X0 310 +-",e);[q(*a) for a in(("Y",Y),("KS",k/(1-Y)),("S0",s0/(1-Y)))]
    print(np.corrcoef([np.log(mu),np.log(k/(1-Y)),Y]).round(2))
Y2=1-s0/60;q("Y if S0=60",Y2)
