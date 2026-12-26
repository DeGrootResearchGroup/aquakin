"""step() on a MEASURED state in a control law: #1962 refuses the setpoint, but the derivative by
every OTHER parameter (and by an initial state, or an influent scale) is silently wrong too, because
the switch time moves with them. One tank, V=100 Q=10 (D=0.1), A -> B at k=0.1, A_in=1, aeration
0.05*(4-A) only while A > 1.5, start A=3.
Closed form: while on,  A = 1.2 + 1.8 exp(-0.25 t); A=1.5 at ts = ln(6)/0.25 = 7.167; then off,
A = 0.5 + 1.0 exp(-0.2 (t-ts)); RIGHT below differentiates exactly this formula (jax.grad of it), at t=15.
"""
from harness import *; warnings.simplefilter("ignore")
from aquakin.plant import *
m=aquakin.load_model_from_file('/home/user/aquakin/tests/fixtures/simple_model.yaml')
def A15(k,sp,A0,Ain=1.,t=15.):
    a=.1+k+.05; s=(.1*Ain+.2)/a; ts=jnp.log((A0-s)/(sp-s))/a; b=.1+k; e=.1*Ain/b
    return e+(sp-e)*jnp.exp(-b*(t-ts))
r=jax.grad(A15,argnums=(0,1,2,3))(.1,1.5,3.,1.)
p=Plant("p",time_unit="s"); p.add_unit(CSTRUnit(name="t",model=m,volume=100.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(species="A",kla_signal="k",do_sat=4.)))
p.add_unit(ExpressionController("c",model=m,signal_name="k",law="0.05*step([A]-sp)",constants={"sp":1.5})); p.connect("t.out","c.measured")
p.add_influent("f",m.influent({"A":1.},Q=10.),to="t.in")
y0=p.initial_state().at[0].set(3.); f=lambda s:s.state[-1:,0]; K="simple_decay.A_to_B.k"
def sv(k=.1,A0=3.,**kw):
    return float(p.solve((0.,15.),params=p.parameter_values({K:k,**kw}),y0=y0.at[0].set(A0),rtol=1e-9).state[-1,0])
print("A(15) solve",sv(),"closed form",float(A15(.1,1.5,3.)))
h=1e-3
print("RIGHT dA/dk",float(r[0]),"FD",(sv(.1+h)-sv(.1-h))/2/h)
for md in("forward","reverse"): print("GOT  ",md,np.asarray(p.dynamic_sensitivity(output_fn=f,t_span=(0.,15.),wrt=[K],mode=md,y0=y0,rtol=1e-8)))
try:
    ts,ys,S=p.solve_sensitivity(None,[K],operating=[{"kind":"influent_concentration","port":"f","species":"A"}],wrt_initial=["t.A"],t_span=(0.,15.),y0=y0)
    print("RIGHT d/dA_in scale, d/dA0",float(r[3]),float(r[2]),"  GOT",np.asarray(S[-1,0,1:]))
    print("RIGHT dA/dsp",float(r[1])); print("GOT",p.dynamic_sensitivity(output_fn=f,t_span=(0.,15.),wrt=["c.sp"],y0=y0))
except Exception as e: print(type(e).__name__,str(e)[:150])
# a fit's uncertainty inherits it (forward and reverse Fisher information; the Laplace std of calibrate)
t=np.array([8.,10.,12.,15.]); J=np.array([float(jax.grad(lambda k:A15(k,1.5,3.,1.,x))(.1)) for x in t])/.01
print("std of k: RIGHT (closed form)",1/np.sqrt(J@J),end=" GOT ")
for md in("forward","reverse"): print(md,plant_fisher_information(p,[("t",["A"])],jnp.asarray(t),[K],sigma=.01,y0=y0,mode=md).std()[K],end=" ")
D=np.array([float(A15(.1,1.5,3.,1.,x)) for x in t]); fit=p.calibrate(D[:,None],t,[K],observables=[("t",["A"])],loss="nll",sigma=.01,laplace=True,y0=y0,params=p.parameter_values({K:.12}))
print("\ncalibrate from 0.12, noise-free: RIGHT 0.1 GOT",fit.params_named[K],"std",fit.params_named_std[K],"converged",getattr(fit,"converged",None))
