from common import *
src=open("opts.py").read().split("for f in(")[0]; exec(src)
for f in("batch","storage","continuous"):
    P=make(f,initial_fraction=.45); p=P.default_parameters(); y=P.initial_state(); te=jnp.asarray([3.,13.,22.,30.,60.]); k=[n for n in P.parameter_names() if not n.endswith(".T")][:2]
    g=lambda q:np.asarray(P.solve((0.,60.),te,q,y0=y,rtol=1e-10,integrator=I()).state)
    fd=np.stack([(g(p.at[P.parameter_index(n)].multiply(1+1e-4))-g(p.at[P.parameter_index(n)].multiply(1-1e-4)))/(2e-4*float(p[P.parameter_index(n)])) for n in k],-1)
    for rt in(1e-4,1e-6,1e-8):
        s=run(f"sbr {f} S {rt:g}",lambda:P.solve_sensitivity(p,k,t_span=(0.,60.),t_eval=te,y0=y,settings=PS(rtol=rt))[2])
        if s is not None: print("    ",k,"rel err vs FD per parameter",[f"{np.abs(s[...,j]-fd[...,j]).max()/np.abs(fd[...,j]).max():.1e}" for j in range(len(k))],flush=True)
