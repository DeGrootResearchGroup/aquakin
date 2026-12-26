import sys; sys.path[:0]=['/opt/trial/hidden','/opt/trial/users/12_hourly']
import os; os.chdir('/opt/trial/users/12_hourly')
from asm1_ref import *
import common as K
full,_=K.load(); S=K.states(full); assert list(K.model.species)==N
Qh=full.gpm.values*5.45099; Th=(full.F.values-32)/1.8
C_=par(16); print('COD/BOD %.3f, mean flow %.0f, COD %.0f TKN %.1f'%(K.R_COD,Qh.mean(),S[:,:7].sum(1).mean(),np.mean([TKN(c,C_) for c in S])))
n=240; tt=np.arange(n)/24.; per=n/24
def inf(t): u=t%per; return np.interp(u,tt,Qh,period=per),np.array([np.interp(u,tt,S[:,j],period=per) for j in range(13)])
for tag,fns,x in (('ideal .998',.002,''),('leaky, effluent TSS ~55',.0105,'')):
    pl=Plant([K.V],K.QR,K.QW,0,par(Th.mean()),do=[1.5],fns=fns)
    cm=(Qh[:,None]*S).sum(0)/Qh.sum(); y=pl.run(lambda t:(Qh.mean(),cm),300,ms=1).y[:,-1]
    r=pl.run(inf,20,y0=y,t_eval=np.arange(0,20.0001,1/24)); s=r.t>=10; nh=r.y[I['SNH']]; q=np.array([inf(t)[0] for t in r.t]); 
    ts=np.array([TSS(pl.split(c,Q)[0]) for c,Q in zip(r.y.T,q)])
    o2=np.array([(otr_need(c,pl.p,pl.S)*K.V+(Q+K.QR)*1.5-0)/453.59 for c,Q in zip(r.y.T,q)])
    nn=nh[s][:240].reshape(10,24).mean(0)
    print(tag,'basin NH3 mean %.2f peak %.2f, average day peaks at hour %d; MLSS %.0f, eff TSS %.0f, alk min %.0f, O2 %.0f lb/d'%(nh[s].mean(),nh[s].max(),nn.argmax(),TSS(r.y[:,-1]),(ts*q)[s].sum()/q[s].sum(),r.y[I['SALK']][s].min()*50,o2[s].mean()))
