"""S of the metal-dosed plant (default corrector) against central FD of the DEFAULT solve; and the SBR's S likewise."""
from common import *
from mix import CASES
import mix
P,y=CASES["mpb"][0]("d"); p=P.default_parameters(); te=jnp.asarray([.3,1.,3.]); nm=P.parameter_names()
print([(n,float(p[i])) for i,n in enumerate(nm)][:14])
wrt=nm[:3]
f=lambda q:np.asarray(P.solve((0.,3.),te,q,y0=y,rtol=1e-9,integrator=I()).state)
sp=list(P.units["t1"].model.species)*2
for n in wrt:
    i=P.parameter_index(n); fds=[(f(p.at[i].multiply(1+h))-f(p.at[i].multiply(1-h)))/(2*h) for h in(1e-2,1e-3)]
    for rt in(1e-5,1e-6,1e-7):
        try: s=np.asarray(P.solve_sensitivity(p,[n],t_span=(0.,3.),t_eval=te,y0=y,settings=PS(rtol=rt,max_steps=60000))[2])[...,0]*float(p[i])
        except Exception as e: print(n,rt,type(e).__name__); continue
        for a in fds: print(f"{n} rtol {rt:g}: |fd|={np.abs(a).max():.3g} max|S-FD|={np.abs(s-a).max():.2g} at {sp[int(np.abs(s-a).max(0).argmax())]}",flush=True)
    print("   FD(1e-2) vs FD(1e-3)",np.abs(fds[0]-fds[1]).max(),flush=True)
