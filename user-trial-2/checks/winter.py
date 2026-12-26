import sys,warnings; sys.path.insert(0,'/opt/trial/hidden'); warnings.simplefilter('ignore')
from asm1_ref import *
import aquakin
m=aquakin.load_model('asm1'); inf=aquakin.characterize_influent(m,flow=14500.,T=282.15,total_cod=520.,filtered_cod=190.,tkn=48.,ammonia=34.,nox=0.,alkalinity=240.)
ci=np.asarray(inf.C)[0]; assert list(m.species)==N
p=par(9); print(dict(zip(N,ci.round(2)))); print('COD',COD(ci),'TKN',TKN(ci,p),'TSS',TSS(ci))
class PM(Plant):
    def split(s,X,Q):
        Qf=Q-s.Qw+s.Qr; Qe=Q-s.Qw
        return np.where(PART,X*s.fns*Qf/Qe,X), np.where(PART,X*(1-s.fns)*Qf/s.Qr,X)
Q=14500.
for T,qw in ((9,932.),(21,932.)):
    p=par(T)
    pl=PM([5000,15000],Q,qw,3*Q,p,do=[None,2.],fns=.0030)
    # calibrate capture to give effluent TSS 12 (model part)
    for it in range(4):
        y=pl.run(lambda t:(Q,ci),400,ms=1).y[:,-1].reshape(2,13); e,u=pl.split(y[-1],Q); tgt=12. ; pl.fns*=tgt/TSS(e)
    C=y[-1]; o2=(otr_need(C,p,pl.S)*15000+ (C[I['SO']])*(5*Q) - (0))/1000
    # O2 supply = consumption + net advective out of aerobic tank
    o2=(otr_need(C,p,pl.S)*15000+5*Q*(C[I['SO']]-y[0][I['SO']]))/1000
    print(T,'NH4 %.2f NO3 %.2f TN %.2f alk %.0f MLSS %.0f WAS %.0f O2 %.0f effTSS %.1f'%(e[I['SNH']],e[I['SNO']],TN(e,p),e[I['SALK']]*50,TSS(C),qw*TSS(C)/1000,o2,TSS(e)))
