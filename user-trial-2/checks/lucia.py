import sys; sys.path.insert(0,'/opt/trial/hidden')
from asm1_ref import *
import openpyxl
MG=3785.411784
R=np.array([r[1:] for r in openpyxl.load_workbook('/opt/trial/users/07_simulator/influent_april.xlsx')['Influent'].iter_rows(min_row=2,values_only=True)],float)
Q,COD_,TKN_,_,_,_,ALK,_,TC=R.T
C=np.zeros((35,13)); 
for n,v in dict(SS=.17*COD_,SI=.06*COD_,XI=.14*COD_,XB_H=.03*COD_,XS=.6*COD_,SNH=.7*TKN_,SALK=ALK).items(): C[:,I[n]]=v
b=.086*.03*COD_+.06*.14*COD_; C[:,I['XND']]=np.maximum(.45*.3*TKN_-b,0); C[:,I['SND']]=.3*TKN_-b-C[:,I['XND']]
Q=Q*MG
qm=Q.mean(); cm=(Q[:,None]*C).sum(0)/Q.sum()
class P2(Plant): pass
def mk(T,X): return Plant([.5*MG,MG,MG],4.2*MG,.06*MG,12.6*MG,par(T),do=[None,2.,2.],fns=18.3/3865*qm/(qm+4.2*MG))
p0=mk(16,0); y=p0.run(lambda t:(qm,cm),500,ms=1).y[:,-1]
Y=y.reshape(3,13); print('ss NH4 %.3f NO3 %.2f MLSS %.0f'%(Y[2][I['SNH']],Y[2][I['SNO']],TSS(Y[2])))
import scipy.integrate as si
nh=[];no=[];o2=[];xs=[]
for d in range(35):
    pl=mk(TC[d],0); r=si.solve_ivp(pl.rhs,(0,1),y,method='BDF',args=((lambda t:(Q[d],C[d])),),t_eval=np.linspace(0,1,25),rtol=1e-6,atol=1e-6)
    Z=r.y.T.reshape(-1,3,13); y=r.y[:,-1]; m=lambda a:np.trapezoid(a,r.t)
    nh.append(m(Z[:,2,I['SNH']])); no.append(m(Z[:,2,I['SNO']])); xs.append(m([TSS(z[2]) for z in Z]))
    Qt=Q[d]+16.8*MG
    o2.append(m([(sum(otr_need(z[k],pl.p,pl.S) for k in (1,2))*MG+Qt*(z[2][I['SO']]-z[0][I['SO']]))/453.59237 for z in Z]))
nh,no,o2,xs=map(np.array,(nh,no,o2,xs)); w=Q[7:]
print('NH4 %.3f NO3 %.2f O2 %.0f lb/d MLSS %.0f'%((nh[7:]*w).sum()/w.sum(),(no[7:]*w).sum()/w.sum(),o2[7:].mean(),xs[7:].mean())); print(nh.round(2), nh.argmax()+1)
