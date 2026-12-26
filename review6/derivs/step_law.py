"""ISSUE #1921 item 4: a step() on a MEASURED state in a control law.

One tank V=100, Q=10, A_in=1, no reaction effect wanted (k=0.1 1/s): dA/dt = 0.1*(1-A) - 0.1*A - pump effect.
The law turns aeration of A on (kla = 2*step(sp-[A])) or a dose; derivatives by sp vs central FD of the solve.
"""
from harness import *; warnings.simplefilter("ignore")
from aquakin.plant import *
m=aquakin.load_model_from_file('/home/user/aquakin/tests/fixtures/simple_model.yaml')
def build(law,consts):
    p=Plant("p",time_unit="s"); p.add_unit(CSTRUnit(name="t",model=m,volume=100.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(species="A",kla_signal="k",do_sat=4.)))
    p.add_unit(ExpressionController("c",model=m,signal_name="k",law=law,constants=consts)); p.connect("t.out","c.measured")
    p.add_influent("f",m.influent({"A":1.},Q=10.),to="t.in"); return p
# A falls from 3 to sp=0.8?  steady without aeration 0.5; start at 3, kla switched OFF when A<sp: crossing once, no chatter
for law,c in (("0.05*step([A]-sp)",{"sp":0.9}),("0.05*step([A]-sp)*Kp",{"sp":0.9,"Kp":1.})):
    p=build(law,c); y0=p.initial_state().at[0].set(3.)
    f=lambda s:s.state[-1:,0]
    q=p.default_parameters(); i=p.parameter_index("c.sp")
    for h in(1e-2,1e-3):
        a,b=[float(f(p.solve((0.,30.),params=q.at[i].add(z),y0=y0,rtol=1e-8))[0]) for z in(h,-h)]; print(law,"RIGHT (FD)",h,(a-b)/2/h)
    for md in("forward","reverse"):
        try: print("GOT",md,p.dynamic_sensitivity(output_fn=f,t_span=(0.,30.),wrt=["c.sp"],mode=md,y0=y0))
        except Exception as e: print("GOT",md,type(e).__name__,str(e)[:200])
