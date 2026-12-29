exec(open("2238/a.py").read().split("PC=aquakin")[0])
from aquakin.integrate import profile as P
i2=m.parameter_index("b_to_c.k2") if callable(getattr(m,"parameter_index",None)) else None
def data(k1,k2,k3):
  n=list(m.default_parameters()); 
  D=R.solve(C0,(0.,20.),jnp.asarray(T),params=jnp.array([k1,k2,k3])); return np.asarray(D.C_named("A")),np.asarray(D.C_named("B"))
none=lambda f:dict.fromkeys(f,"none")
for nz in (1.,1e-2,1e-5,1e-6):
  for s in (1,-1):
    a,b=data(.1,0.,.2); fit(f"true k2 = 0, noise {.02*nz:.0e} {s:+d}",np.column_stack([b+s*W2*nz]),["k1","k2"],observed_species=["B"],transforms=none(["k1","k2"]),initial_params=None)
for e in (1e-2,1e-4,1e-6,1e-8,0.):
  y=(A+W)[:,None]; fit(f"A + {e} B, k2 weak, noise .02",y,["k1","k2"],observation_fn=lambda C,pr,e=e:jnp.stack([C[0]+e*C[1]]))
for off,nz in ((1e3,1e-3),(1e6,1e-3),(1e6,1e-6)):
  y=(off+A+W*nz)[:,None]; fit(f"offset {off:g}, noise {.02*nz:.0e}",y,["k1"],observation_fn=lambda C,pr,o=off:jnp.stack([o+C[0]]))
fit("cancelling",1-(A+W)[:,None],["k1","k2","k3"],observation_fn=lambda C,p:jnp.stack([C[1]+C[2]+C[3]]))
y=np.column_stack([A+W,np.zeros(5)]); fit("an output that is all zero",y,["k1","k2"],observation_fn=lambda C,p:jnp.stack([C[0],0*C[1]]))
fit("exact data",A[:,None],["k1","k3"],observed_species=["A"])
