from common import *
m=load_model("precipitation_metal_phosphate_equilibrium"); p=m.default_parameters(); C0=m.default_concentrations(); c=m.default_conditions()
print(sys.argv[1:],np.asarray(BatchReactor(m,c).atol)[:3])
reuse=sys.argv[1]=="reuse"; rt=float(sys.argv[2]); T=float(sys.argv[3])
for ms in(int(sys.argv[4]),):
    y=go(lambda:BatchReactor(m,c,settings=SolverSettings(rtol=rt,integrator=IC(reuse,max_steps=ms))).solve(C0,(0.,T),jnp.asarray([T]),params=p).C); print("max_steps",ms,y[1],f"{y[2]:.1f}s",None if y[0] is None else np.linalg.norm(y[0]),flush=True)
