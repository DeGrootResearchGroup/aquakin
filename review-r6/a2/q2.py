from lib import *
M='''
model: {name: slow}
species:
  - {name: S, units: g/m3, default_concentration: 50.0}
  - {name: X, units: g/m3, default_concentration: 20.0}
parameters:
  mu: {value: MU, units: 1/TU}
  b: {value: BB, units: 1/TU}
  K: {value: 10.0, units: g/m3}
clip_negative_states: true
reactions:
  - {name: g, rate: "mu*monod([S],K)*[X]", stoichiometry: {S: -2, X: 1}}
  - {name: d, rate: "b*[X]", stoichiometry: {X: -1}}
'''
sec={"d":86400,"h":3600,"min":60,"s":1}
def run(ptu, mtu="d"):
    f=sec[mtu]/86400
    m,_=load(M.replace("MU",repr(.3*f)).replace("BB",repr(.02*f)).replace("TU",mtu))
    q=sec[ptu]/86400
    p=aquakin.Plant("p",time_unit=ptu)
    p.add_unit(aquakin.CSTRUnit("t",m,volume=2000.,input_port_names=["in"]))
    p.add_influent("f",m.influent({"S":300.},Q=200.*q if ptu==mtu else 200.*f,T=293.15),to="t.in")
    return p,m
# D=0.1/d: mu S/(K+S)=0.12 -> S=0.12*10/(0.18)=6.667; X = D(300-S)/(2*0.12)
S=0.12*10/0.18; X=0.1*(300-S)/(2*.12); print("exact",S,X)
for ptu in ("d","h","s"):
    for mtu in {"d",ptu}:
        p,m=run(ptu,mtu)
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            r=p.steady_state(); print(ptu,mtu,"PTC",np.asarray(r.state),r.converged,r.residual)
            r=p.steady_state(y0=jnp.array([300.,1.])); print(ptu,mtu,"PTC near washout",np.asarray(r.state),r.converged,r.residual)
            r=p.steady_state(y0=jnp.array([300.,1e-3])); print(ptu,mtu,"PTC near washout",np.asarray(r.state),r.converged,r.residual)
            r=p.run_to_steady_state(max_time=1000*86400/sec[ptu]); print(ptu,mtu,"FWD",np.asarray(r.state),r.converged,r.residual,r.time*sec[ptu]/86400,"d")
            s=p.solve(t_span=(0,100*86400/sec[ptu])); print("  solve 100 d",np.asarray(s.state[-1]))
            print([str(w.message)[:150] for w in ws][:4])
