from common import *
# does ignoring decay/hydrolysis matter? full flask: spiked minus unspiked
def tot(C,p): return our_fn(C,p)
p=P(muH=4.4,KS=20.)
XSss=None
def run(S,X,XS,p,te=t):
    c=m.concentrations({"SS":S,"XB_H":X,"XS":XS,"SO":7.,"SNH":20.,"SALK":7.},base="zero")
    s=r.solve(c,(0,120.),te,params=p,time_unit="min"); return np.array([float(our_fn(x,p)) for x in s.C]),s
for XS in (0.,15.):
    _,w=run(0.,310.,XS,p); ssb=float(w.C_named("SS")[-1])
    a,_=run(119.+ssb*0,302.,XS,p); b,_=run(0.,302.,XS,p); c,_=run(119.,302.,0.,P(muH=4.4,KS=20.,kh=0.))
    print("XS",XS,"baseline",b[::8].round(2)); print("diff ",(a-b)[::8].round(2)); print("kh=0 ",c[::8].round(2))
