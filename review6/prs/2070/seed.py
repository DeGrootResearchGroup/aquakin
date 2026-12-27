"""d(SNH)/d(start of XB_A) of asm1 tanks without nitrifiers, at seed exactly 0 and at tiny seeds, against differences and scipy. RIGHT: difference of the solve from positive seeds."""
import sys,warnings; warnings.simplefilter("ignore"); sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/prs/2123")
import aquakin,jax,jax.numpy as jnp,numpy as np,battery as Q
print(aquakin.__file__); a=Q.a; n=1
p=Q.line(Q.ser([0,60],C=[Q.vec(XB_A=0.)]*2),n=n); o=p.initial_state(); o,_=p._state_layout["t0"]; ia=o+a.species_index["XB_A"]; j=o+a.species_index["SNH"]; y0=p.initial_state().at[ia].set(0.); v=p.default_parameters(); T=4.
f=lambda s,r=1e-9:p.solve((0,T),jnp.array([T]),params=v,y0=y0.at[ia].set(s),rtol=r,atol=1e-13).state[-1]
for s in (0.,1e-12,1e-6): g=jax.jacrev(f)(s); print("AD at seed",s,"dSNH",float(g[j]),"dXB_A",float(g[ia]),flush=True)
print("difference seeds 0 and 1e-4: dSNH",float(f(1e-4)[j]-f(0.)[j])/1e-4,"dXB_A",float(f(1e-4)[ia]-f(0.)[ia])/1e-4,flush=True)
F=lambda y:p._rhs(jnp.asarray(0.),y,v); J0=jax.jacfwd(F)(y0)[ia,ia]; print("rhs: dX'/dX at 0",float(J0),"difference",float((F(y0.at[ia].set(1e-6))-F(y0))[ia])/1e-6,"at 1e-9",float(jax.jacfwd(F)(y0.at[ia].set(1e-9))[ia,ia]))
