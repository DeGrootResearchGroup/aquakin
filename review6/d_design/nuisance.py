"""design_criterion(subset=) when the nuisance quantities are not all determined."""
from common import *
rng=np.random.default_rng(0)
def ref(J,sub,crit):
    # information about sub with nuisances projected out (least squares / pseudo-inverse)
    nui=[i for i in range(J.shape[1]) if i not in sub]
    Q=J[:,sub]-J[:,nui]@np.linalg.lstsq(J[:,nui],J[:,sub],rcond=1e-10)[0]
    S=Q.T@Q; w=np.linalg.eigvalsh(S)
    return {"D":np.log(w).sum(),"A":(1/w).sum(),"E":w[0],"modified_E":w[-1]/w[0]}[crit]
nm=["a","n1","n2"]
J0=rng.normal(size=(8,3))
cases={"nuisance unseen (zero column)":J0*[1,1,0],
 "nuisance pair confounded (n1*n2 only)":np.c_[J0[:,0],J0[:,1],J0[:,1]],
 "confounded, ratio 3":np.c_[J0[:,0],J0[:,1],3*J0[:,1]],
 "confounded, 0.1/0.3":np.c_[J0[:,0],0.1*J0[:,1],0.3*J0[:,1]],
 "a confounded with n1":np.c_[J0[:,0],J0[:,0],J0[:,1]],
 "regular":J0}
for k,J in cases.items():
    for c in ("D","A","E","modified_E"):
        got=aquakin.design_criterion(J.T@J,c,subset=["a"],names=nm)
        print(f"{k:40s}{c:11s} got {got!r:24}  right {ref(J,[0],c):.6g}")
    r=aquakin.identifiability(J.T@J,names=nm,values=dict.fromkeys(nm,1.))
    print("    identifiability std:",r.std)
