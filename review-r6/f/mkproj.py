import sys,os,textwrap,pathlib,numpy as np
P=pathlib.Path(sys.argv[1]); P.mkdir(exist_ok=True); 
(P/"models").mkdir(exist_ok=True)
(P/"models/dec.yaml").write_text("""model: {name: dec, version: '1', description: decay}
species:
  - {name: A, units: g/m3, default_concentration: 10}
  - {name: B, units: g/m3, default_concentration: 0}
parameters:
  k: {value: 2.0, units: 1/d, bounds: [0.01, 100], transform: positive_log, prior: {mean: 4.0, std: 0.5}}
  k2: {value: 0.5, units: 1/d, bounds: [0.01, 100], transform: positive_log}
reactions:
  - {name: r1, rate: "k*[A]", stoichiometry: {A: -1, B: 1}}
  - {name: r2, rate: "k2*[B]", stoichiometry: {B: -1}}
""")
(P/"plant.yaml").write_text("""format: 2
models:
  dec: {source: models/dec.yaml}
units:
  feed: {kind: influent, model: dec, Q: 100.0, composition: {A: 100.0}}
  tank: {kind: cstr, model: dec, volume: 50.0}
connections:
  - feed.out -> tank.in
""")
def st(n,s,files={}):
    d=P/"studies"/n; d.mkdir(parents=True,exist_ok=True); (d/"study.yaml").write_text(textwrap.dedent(s))
    for f,t in files.items(): (d/f).write_text(t)
rng=np.random.default_rng(1)
t=np.array([.05,.1,.2,.4,.7,1,1.5,2.])
# CSTR: Q/V=2; A(0)=10, dA=2*(100-A)-3A ; k true 3
A=200/5+(10-40)*np.exp(-5*t); 
from scipy.integrate import solve_ivp
sol=solve_ivp(lambda t,y:[200-5*y[0],3*y[0]-2.8*y[1]],(0,2),[10,0],t_eval=t,rtol=1e-10,atol=1e-10).y
csv="t,tank.out.A,tank.out.B\n"+"\n".join(f"{a},{b},{c}" for a,b,c in zip(t,sol[0]+rng.normal(0,.5,8),sol[1]+rng.normal(0,.5,8)))+"\n"
obs="observables: [{stream: tank.out, channels: [A, B]}]"
# reactor data
rA=10*np.exp(-3*t); rB=10*3/(0.8-3)*(np.exp(-3*t)-np.exp(-.8*t))
rcsv="t,A,B\n"+"\n".join(f"{a},{b},{c}" for a,b,c in zip(t,rA+rng.normal(0,.1,8),rB+rng.normal(0,.1,8)))+"\n"
R="reactor: {model: ../../models/dec.yaml}"
st("sim","study: {kind: simulate, flowsheet: ../../plant.yaml, time: {t_span: [0, 2], t_eval: {start: 0, stop: 2, num: 21}}, streams: [tank.out], states: all, %s}"%obs.replace("observables","observables"))
st("cal","study: {kind: calibrate, flowsheet: ../../plant.yaml, free: [dec.k, dec.k2], %s, data: d.csv, sigma: 0.5}"%obs,{"d.csv":csv})
st("caln","study: {kind: calibrate, flowsheet: ../../plant.yaml, free: [dec.k, dec.k2], %s, data: d.csv, estimate_sigma: true, use_priors: false}"%obs,{"d.csv":csv})
st("prof","study: {kind: profile, flowsheet: ../../plant.yaml, free: [dec.k, dec.k2], %s, data: d.csv, sigma: 0.5, profile: dec.k, grid: {start: 2, stop: 4.5, num: 9}, use_priors: false}"%obs,{"d.csv":csv})
st("profs","study: {kind: profile, flowsheet: ../../plant.yaml, free: [dec.k, dec.k2], %s, data: d.csv, estimate_sigma: true, profile: dec.k, grid: {start: 2, stop: 4.5, num: 9}, use_priors: false}"%obs,{"d.csv":csv})
st("fish","study: {kind: fisher, flowsheet: ../../plant.yaml, free: [dec.k, dec.k2], %s, t_obs: [0.1,0.5,1.0,2.0], sigma: 0.5}"%obs)
st("rank","study: {kind: rank, flowsheet: ../../plant.yaml, free: [dec.k, dec.k2], candidates: [{name: a, sigma: 0.5, observables: [{stream: tank.out, channels: [A]}]},{name: b, sigma: 0.5, observables: [{stream: tank.out, channels: [B]}]},{name: ab, sigma: [0.5,1.0], observables: [{stream: tank.out, channels: [A,B]}]}], t_obs: [0.1,0.5,1.0,2.0]}")
st("post","study: {kind: posterior, fit: cal, n_chains: 2, n_draws: 300, n_warmup: 200, seed: 1}")
st("postn","study: {kind: posterior, fit: caln, n_chains: 2, n_draws: 300, n_warmup: 200, seed: 1}")
E1="experiments: [{initial: {A: 10}, data: r.csv}]"
st("rcal","study: {kind: calibrate, %s, observed: [A, B], %s, free: [k, k2], sigma: 0.1}"%(R,E1),{"r.csv":rcsv})
st("rpost","study: {kind: posterior, fit: rcal, n_chains: 2, n_draws: 300, n_warmup: 200, seed: 1}")
st("rprof","study: {kind: profile, %s, observed: [A, B], %s, free: [k, k2], sigma: 0.1, profile: k, grid: {start: 2.5, stop: 3.5, num: 9}, use_priors: false}"%(R,E1),{"r.csv":rcsv})
st("rfish","study: {kind: fisher, %s, observed: [A, B], experiments: [{initial: {A: 10}}], free: [k, k2], sigma: 0.1, t_obs: [0.1,0.5,1.0]}"%R)
st("eval","study: {kind: evaluate, simulation: sim, limits: [{stream: tank.out, channel: A, max: 60}]}")
