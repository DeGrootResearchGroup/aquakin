"""Independent test of the several-output correction (two and three outputs, estimated noise): Monte Carlo on the linearized model of unc.py.
RIGHT: the reported variance should average the estimates' true variance, and a nominal 95 % interval cover 95 % (0.6.0's used the RMS noise and 1.96)."""
import numpy as np; from scipy.stats import t as T
rng=np.random.default_rng(0); te=np.linspace(.1,2,7)
for n in (7,14):
    t=np.linspace(.1,2,n); J=np.stack([np.stack([np.exp(-t)*t*4,t*0+1.],1),np.stack([1-np.exp(-2*t),-2*t],1),np.stack([t*2,np.sin(3*t)*2],1)]); s=np.array([.5,.3,.8]); B=20000; hit=np.zeros((2,2)); V=np.zeros((2,2)); est=[]
    for b in range(B):
        y=rng.normal(size=(3,n))*s[:,None]; th=np.zeros(2); sh=s.copy()
        for _ in range(25):
            A=sum(J[j].T@J[j]/sh[j]**2 for j in range(3)); th=np.linalg.solve(A,sum(J[j].T@y[j]/sh[j]**2 for j in range(3))); sh=np.sqrt(((y-J@th)**2).mean(1))
        F=np.stack([J[j].T@J[j]/sh[j]**2 for j in range(3)]); c0=np.linalg.inv(F.sum(0)); nu=n-np.array([np.sum(c0*f) for f in F]); G=F*(nu/n)[:,None,None]; c=np.linalg.inv(G.sum(0)); sj=np.einsum('ia,jab,ib->ij',c,G,c); d=np.diag(c)**2/(sj**2/nu).sum(1)
        est.append(th); V[0]+=np.diag(c0); V[1]+=np.diag(c); hit[0]+=np.abs(th)<1.96*np.sqrt(np.diag(c0)); hit[1]+=np.abs(th)<T.ppf(.975,d)*np.sqrt(np.diag(c))
    v=np.var(est,0); print(n,'per output: reported/true variance, uncorrected',V[0]/B/v,'corrected',V[1]/B/v,'| coverage uncorrected',hit[0]/B,'corrected',hit[1]/B)
