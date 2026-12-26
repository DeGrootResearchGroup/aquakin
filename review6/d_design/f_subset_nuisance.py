"""Ds criterion when a nuisance quantity is not determined but the scored one is."""
from common import *
m=load("""
model: {name: two, version: "1.0", description: "A->B, C->D", references: []}
species: [{name: A, units: mg/L},{name: B, units: mg/L},{name: C, units: mg/L},{name: D, units: mg/L}]
conditions: [{name: T, units: K, default: 293.15}]
reactions:
  - {name: r1, rate: "k1*[A]", parameters: {k1: {value: 0.2, units: "s-1", transform: positive_log}}, stoichiometry: {A: -1, B: 1}}
  - {name: r2, rate: "k2*[C]", parameters: {k2: {value: 0.1, units: "s-1", transform: positive_log}}, stoichiometry: {C: -1, D: 1}}
""")
r=tight(m); C0=jnp.array([1.,0,1.,0]); t=jnp.linspace(1,10,6)
E=lambda obs,sig:aquakin.Experiment(C0,t,sigma=sig,observed_species=obs)
cands=[E(["A"],.3),E(["A","C"],.1),E(["A"],.01),E(["A","C"],.05)]
rk=aquakin.rank_experiments(r,cands,["r1.k1","r2.k2"],subset=["r1.k1"])
tt=np.asarray(t); inf=lambda s:np.sum((0.2*tt*np.exp(-.2*tt)/s)**2)
right={i:np.log(inf(s)) for i,s in enumerate((.3,.1,.01,.05))}
print("got  ",[(c.index,round(c.value,4)) for c in rk]); print("right",sorted(((i,round(v,4)) for i,v in right.items()),key=lambda x:-x[1]),"(k2 does not touch A, so F_ss = sum (k t A/s)^2)")
fim=aquakin.fisher_information(r,cands[2],["r1.k1","r2.k2"])
print("identifiability std of the same design:",aquakin.identifiability(fim).std,"; expected k1 std",.2/np.sqrt(inf(.01)))
for c in ("D","A","E","modified_E"): print(c,"got",aquakin.design_criterion(fim,c,subset=["r1.k1"]))
try: aquakin.optimize_experiment(r,cands[2],["r1.k1","r2.k2"],subset=["r1.k1"],time_bounds=(.1,20.))
except ValueError as e: print("optimize_experiment:",str(e)[:120])
# confounded pair, answer decided by round-off
J=np.c_[np.random.default_rng(0).normal(size=(8,2)),np.zeros(8)]
print("n1,n2 confounded, n2 = r*n1; right value the same for every r:")
for q in (1,3,.1,7,.3):
    J[:,2]=q*J[:,1]; print("  r=",q,"got",aquakin.design_criterion(J.T@J,"D",subset=["a"],names=["a","n1","n2"]))
