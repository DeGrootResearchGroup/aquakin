import aquakin,tempfile,os
def org(clock="d",f=1.):
    """S renewed at rate D (a chemostat written as reactions); X grows on S and O; X<->L lysis pair; W (large, stiff) partner; Z eats X. X, L, Z absent."""
    k=lambda v:repr(v/f)
    y=f"""model: {{name: org, version: '1.0', description: x, references: []}}
species:
"""+"".join(f"  - {{name: {s}, description: {s}, units: g/m3, default_concentration: {c}}}\n" for s,c in (("X",0.),("L",0.),("Z",0.),("S",50.),("N",20.),("W",300.)))+"""conditions:
  - {name: T, description: T, units: K, default: 293.15}
reactions:
"""
    for n,r,ps,st in (("in","D*(100-[S])",dict(D=.2),dict(S=1)),("inN","D2*(40-[N])",dict(D2=.2),dict(N=1)),
      ("w1","kw*[W]*[S]/(10+[S])*[N]/(1+[N])",dict(kw=3.),dict(W=.5,S=-1,N=-.05)),("w2","bw*[W]",dict(bw=.9),dict(W=-1,S=.6)),
      ("gx","mu*[S]/(5+[S])*[N]/(1+[N])*[X]",dict(mu=1.6),dict(X=1,N=-3,S=-.2)),("ly","kl*[X]",dict(kl=.3),dict(X=-1,L=1)),("re","kr*[L]",dict(kr=.2),dict(L=-1,X=.5)),("ox","bx*[X]",dict(bx=.2),dict(X=-1)),
      ("gz","q*[X]/(5+[X])*[Z]",dict(q=.8),dict(X=-2,Z=1)),("dz","bz*[Z]",dict(bz=.1),dict(Z=-1))):
        y+=f"  - name: {n}\n    description: {n}\n    rate: \"{r}\"\n    parameters:\n"+"".join(f"      {p}: {{value: {k(v)}, units: \"{clock}-1\", bounds: [{k(v/50)}, {k(v*50)}]}}\n" for p,v in ps.items())+"    stoichiometry: {"+", ".join(f"{a}: {b}" for a,b in st.items())+"}\n"
    p=os.path.join(tempfile.mkdtemp(),"o.yaml"); open(p,"w").write(y); return aquakin.load_model_from_file(p)
AB=["X","L","Z"]
