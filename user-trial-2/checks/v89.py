import sys,warnings; sys.path.insert(0,'/opt/trial/hidden'); warnings.simplefilter('ignore')
from asm1_ref import *
import aquakin; m=aquakin.load_model('asm1')
f=lambda Q,T,c,t,n,a:np.asarray(aquakin.characterize_influent(m,flow=Q,T=T,total_cod=c,tkn=t,ammonia=n,alkalinity=a).C)[0]
c8=f(5000.,287.,400.,38.,26.,250.); c9=f(2400.,286.,450.,45.,30.,280.)
print('chk',COD(c8),TKN(c8,par()),COD(c9),TKN(c9,par()))
for T,w,ts in ((14,80,12.3),(14,110,10.8),(14,160,9.5),(9,80,12.9),(9,110,11.3),(9,160,9.7)):
    p=par(T); pl=Plant([600,1800],5000,w,15000,p,do=[None,2.],fns=.0015)
    for _ in range(4):
        y=pl.run(lambda t:(5000.,c8),500,ms=1).y[:,-1].reshape(2,13); e,u=pl.split(y[-1],5000.); pl.fns*=ts/TSS(e)
    print('8:',T,w,'NH4 %.2f NO3 %.2f TN %.2f MLSS %.0f'%(e[I['SNH']],e[I['SNO']],TN(e,p),TSS(y[-1])),flush=True)
def s9(k,w,T=13.):
    p=par(T); pl=Plant([2000],2400,w,0,p,kla=[k],sat=8.,fns=.002); r=pl.run(lambda t:(2400.,c9),600,ms=1); e,u=pl.split(r.y[:,-1],2400.); return pl,e,r.y[:,-1]
for k,w in ((120,45),(60,30),(60,45),(60,70),(180,70),(50,45),(50,70),(50,30),(40,45)):
    pl,e,C=s9(k,w); print('9:',k,w,'NH4 %.2f NO3 %.2f TN %.2f MLSS %.0f'%(e[I['SNH']],e[I['SNO']],TN(e,pl.p),TSS(C)),flush=True)
for T in (13.,8.):
    pl,e,C=s9(50,45,T); r=pl.run(lambda t:(2400*(1+.35*np.sin(2*np.pi*t)),c9),14,y0=C,t_eval=np.arange(0,14.001,1/96)); s=r.t>=7
    q=2400*(1+.35*np.sin(2*np.pi*r.t))-45; E=np.array([pl.split(c,qq+45)[0] for c,qq in zip(r.y.T,q)]); nh=E[:,I['SNH']]; tn=np.array([TN(x,pl.p) for x in E]); fw=lambda a:np.trapezoid(a[s]*q[s],r.t[s])/np.trapezoid(q[s],r.t[s])
    o=50*(8-r.y[I['SO']])*2000/1000; print('dyn',T,'peak %.2f mean %.2f TN %.2f O2 %.0f kg/d /1.8= %.0f kWh/d DO %.2f'%(nh[s].max(),fw(nh),fw(tn),np.trapezoid(o[s],r.t[s])/7,np.trapezoid(o[s],r.t[s])/7/1.8,r.y[I['SO']][s].mean()))
print('BSM kWh: 8/1.8/1000*V*kla =',8/1800*2000*50)
