"""adjoint_trajectory params_grad for a switch time in a control law (so it runs on v0.6.0). RIGHT by FD of the solve."""
import sys; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/derivs")
from harness import *; warnings.simplefilter("always")
from aquakin.plant import *
m=aquakin.load_model_from_file('/home/user/aquakin/tests/fixtures/simple_model.yaml')
p=Plant("p",time_unit="s"); p.add_unit(CSTRUnit(name="t",model=m,volume=100.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(species="A",kla_signal="k",do_sat=4.)))
p.add_unit(ExpressionController("c",model=m,signal_name="k",law="0.2*step(t-t_on)",constants={"t_on":7.})); p.connect("t.out","c.measured"); p.add_influent("f",m.influent({"A":1.},Q=10.),to="t.in")
f=lambda x:float(p.solve((0.,12.),params=p.parameter_values({"c.t_on":x}),rtol=1e-10).state[-1,0])
print("FD",[(f(7+h)-f(7-h))/2/h for h in(1e-2,1e-3)]); T=p.adjoint_trajectory(("t","A"),(0.,12.),[0.,12.]); print("GOT",T.params_grad[p.parameter_index("c.t_on")])
