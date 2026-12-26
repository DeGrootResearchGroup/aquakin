"""Time events and output times are merged within 1e-9 *absolute* native time units (max(1, span)), so a run shorter
than ~1 us in a model in seconds (pulse radiolysis, flash photolysis) gets a dose at the wrong time or not at all.
Right answer: closed form A(t); independently, the same run in scaled time (k in 1/s -> same numbers) is right."""
from common import *
import tempfile
def model(k):
    t=open(FX+"simple_model.yaml").read().replace("value: 0.1",f"value: {k}").replace("        bounds: [1.0e-3, 10.0]\n","")
    f=tempfile.NamedTemporaryFile("w",suffix=".yaml",delete=False); f.write(t); f.close(); return aquakin.load_model_from_file(f.name)
for tau in (1.,1e-7,1e-9,1e-10):          # 1/k = 10 tau, span 20 tau, second pulse at 0.5 tau, third at 10 tau
    m=model(0.1/tau); r=BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=1e-9))
    s=r.solve(jnp.array([1.,0.]),(0.,20*tau),jnp.array([5.,20.])*tau,events=[Event(at_times=[.5*tau,10*tau],apply=lambda t,y,p:y.at[0].add(1.))])
    e=lambda x:np.exp(-.1*x); print(f"span {20*tau:.0e} s  got A={np.asarray(s.C[:,0]).round(5)} doses logged at t/span={[round(t/20/tau,4) for t,_ in s.events_log]}   right A={np.round([e(5)+e(4.5),e(20)+e(19.5)+e(10)],5)} at [0.025, 0.5]")
# a detector that samples 0.5 ns after a pulse in a 20 us run
m=model(1e5); r=BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=1e-9))
s=r.solve(jnp.array([1.,0.]),(0.,2e-5),jnp.array([1e-5+5e-10,2e-5]),events=[Event(at_times=[1e-5],apply=lambda t,y,p:y.at[0].add(1.))])
print("0.5 ns after a pulse at 10 us: got",float(s.C[0,0]),"right",np.exp(-1.00005)+np.exp(-5e-5))
