"""#1921 item 7: steady_state_sensitivity of an ASM1 IFAS unit without film growth."""
from harness import *; warnings.simplefilter("ignore")
from aquakin.plant import *
a=aquakin.load_model("asm1")
p=Plant("p",time_unit="d")
p.add_unit(IFASUnit(name="i",model=a,input_port_names=["in"],volume=1000.,fill_fraction=.4,specific_surface_area=500.,biofilm_thickness=5e-4,n_layers=3,aeration=Aeration(kla=240.),conditions={"T":293.15}))
p.add_influent("f",a.influent({"SS":60.,"SNH":30.,"XB_H":50.,"XS":100.,"SALK":7.},Q=5000.),to="i.in")
s=p.steady_state(); j=a.species_index["SNH"]; print("converged",s.converged,"SNH",s.state[j])
o=lambda y:y[jnp.asarray([j])]; k="asm1.muA"
S,J=p.steady_state_sensitivity(output_fn=o,wrt=[k],state=s.state,return_jacobian=True); print("GOT IFT",S)
J=np.asarray(J); z=np.where(~J.any(1))[0]; print("zero rows of J:",z.size, "of",J.shape[0])
pp=p.default_parameters(); i=p.parameter_index(k)
print("GOT jax.grad(steady_state)",end=" ")
try: print(jax.grad(lambda v:p.steady_state(pp.at[i].set(v),y0=s.state).state[j])(pp[i]))
except Exception as e: print(type(e).__name__,str(e)[:300])
for h in(1e-3,1e-4):
    A,B=[p.steady_state(pp.at[i].add(d),y0=s.state,tol=1e-10).state[j] for d in(h,-h)]; print("RIGHT FD",h,(A-B)/2/h)
