"""k1 fast decay A->B->Z at k1 /s and k2, tank of 10 min fed 1 g/m3, seconds clock, starting with A=1. RIGHT: closed form."""
from common import *
import fast
from fast import tank
Y="""
model: {{name: fd, version: "1.0", description: "fast decay", references: []}}
species:
  - {{name: A, description: a, units: g/m3, default_concentration: 1.0}}
  - {{name: B, description: a, units: g/m3, default_concentration: 0.0}}
conditions:
  - {{name: T, description: t, units: K, default: 293.15}}
reactions:
  - {{name: r1, description: d, rate: "k*[A]", parameters: {{k: {{value: {k}, units: {u}-1, bounds: [1.0e-20, 1.0e20]}}}}, stoichiometry: {{A: -1, B: +1}}}}
"""
def mk(k,u):
    open(f"fd_{SIDE}.yaml","w").write(Y.format(k=k,u=u)); return aquakin.load_model_from_file(f"fd_{SIDE}.yaml")
for kps in (1.,1e3,1e6):
    for u in("s","d"):
        d=1. if u=="s" else 86400.
        m=mk(kps*d,u); fast.QU=1./d; P,y,sc=tank(m,u,[1.,0.],600.,[1.,0.]); p=P.default_parameters()
        D=1/600.; te=np.array([0.,.1/kps,1/kps,10/kps,60.]); Ass=D/(D+kps); A=Ass+(1-Ass)*np.exp(-(D+kps)*te)
        i=P.parameter_index("fd.r1.k") if "fd.r1.k" in P.parameter_names() else 0
        L=D+kps; dA=(-D/L**2)*(1-np.exp(-L*te))-(1-Ass)*te*np.exp(-L*te)
        for rt in(1e-4,1e-6,1e-8,1e-10):
            for at in(None,):
                a=run(f"k={kps:g}/s {u} ff rtol{rt:g}",lambda:P.solve((0.,60./d),jnp.asarray(te/d),p,y0=y,rtol=rt,atol=rt*1e-3,forward_fast=True,integrator=I(max_steps=30000)).state)
                s=run(f"k={kps:g}/s {u} S rtol{rt:g}",lambda:P.solve_sensitivity(p,[P.parameter_names()[i]],t_span=(0.,60./d),t_eval=jnp.asarray(te/d),y0=y,settings=PS(rtol=rt,atol=rt*1e-3,max_steps=30000))[2])
                if a is not None: print("     GOT-RIGHT A, in rtol:",f"{np.max(np.abs(a[:,0]-A))/rt:.3g}",end=" ")
                if s is not None: print("S rel",f"{np.max(np.abs(s[:,0,0]*d-dA))/np.max(np.abs(dA)):.3g}",end="")
                print(flush=True)
save("fast2")
