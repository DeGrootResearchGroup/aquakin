import aquakin, tempfile, os, numpy as np
sp="S X X2 A B C D E G".split()
P=dict(mu=2.,K=5.,b=.1,q=1.,KX=5.,b2=.05,kab=.2,ksq=.01,ks=.3,kth=.1,kc=.02,thr=5.)
R=[("g","mu*[S]/(K+[S])*[X]",dict(S=-2,X=1),"mu K"),("d","b*[X]",dict(X=-1),"b"),
("p","q*[X]/(KX+[X])*[X2]",dict(X=-2,X2=1),"q KX"),("d2","b2*[X2]",dict(X2=-1),"b2"),
("ab","kab*[A]*[B]",dict(A=-1,B=-1,D=1),"kab"),("sq","ksq*[A]**2",dict(A=-1,E=1),"ksq"),
("rt","ks*[E]/(0.01+[E])",dict(E=-1,G=1),"ks"),("th","kth*max([A]-thr,0)",dict(A=-1,C=1),"kth thr"),
("ca","kc*[C]*[A]",dict(A=-1,C=1),"kc")]
def yaml(clock="d",scale=1.):
    t="model:\n  name: trap\n  version: '1.0'\n  description: x\n  references: []\nspecies:\n"
    for s in sp: t+=f"  - {{name: {s}, description: {s}, units: g/m3, default_concentration: 0.0}}\n"
    t+="conditions:\n  - {name: T, description: T, units: K, default: 293.15}\nreactions:\n"
    for n,r,st,ps in R:
        t+=f"  - name: {n}\n    description: {n}\n    rate: \"{r}\"\n    parameters:\n"
        for p in ps.split(): t+=f"      {p}: {{value: {P[p]/(scale if p not in('K','KX','thr') else 1)!r}, units: \"{'g/m3' if p in('K','KX','thr') else clock+'-1'}\"}}\n"
        t+="    stoichiometry: {"+", ".join(f"{k}: {v}" for k,v in st.items())+"}\n"
    return t
def model(clock="d",scale=1.):
    d=tempfile.mkdtemp(); f=os.path.join(d,"trap.yaml"); open(f,"w").write(yaml(clock,scale))
    return aquakin.load_model_from_file(f)
def rates(y):
    S,X,X2,A,B,C,D,E,G=np.maximum(y,0); p=P
    r=[p["mu"]*S/(p["K"]+S)*X,p["b"]*X,p["q"]*X/(p["KX"]+X)*X2,p["b2"]*X2,p["kab"]*A*B,p["ksq"]*A*A,p["ks"]*E/(.01+E),p["kth"]*max(A-p["thr"],0),p["kc"]*C*A]
    d=np.zeros(9)
    for ri,(n,_,st,_) in zip(r,R):
        for k,v in st.items(): d[sp.index(k)]+=v*ri
    return d
