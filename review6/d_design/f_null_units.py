"""Only the product k*X0 is seen, so neither can be determined. Which one is said to be depends on units."""
from common import *
import warnings
t=jnp.linspace(1,10,8)
print("y = k*X0*t, sigma 0.01; k and X0 are not identifiable: right std = inf for both")
for k,X in((1.,1.),(1e-3,1.),(1e-4,10.),(5e9,1e-9)):
    F=aquakin.fisher_information_from_fn(lambda q:q[0]*q[1]*t,jnp.array([k,X]),names=["k","X0"],sigma=.01*k*X)
    for b in(("conditional","full") if "bound" in aquakin.identifiability.__code__.co_varnames else ("(no bound=)",)):
        r=aquakin.identifiability(F,**({"bound":b} if b[0]!="(" else {})); print(f"  k={k:g} X0={X:g} {b:11s} relative std got",{a:float(f'{v:.3g}') for a,v in r.relative_std.items()},"direction",{a:round(v,2) for a,v in r.directions[0].loadings.items()})
m=load("""
model: {name: probe, version: "1.0", description: "P is consumed by X, X in excess", references: []}
species: [{name: P, units: mol/L, default_concentration: 1.0e-6},{name: X, units: mol/L, default_concentration: 1.0e-10}]
conditions: [{name: T, units: K, default: 293.15}]
reactions:
  - {name: r, rate: "k*[P]*[X]", parameters: {k: {value: 5.0e+9, units: "L/mol/s"}}, stoichiometry: {P: -1}}
""")
R=tight(m); C0=jnp.array([1e-6,1e-10]); t=jnp.linspace(.5,6,10)
print("reactor: dP/dt = -k X P with X constant: only k*X0 is seen (transform: none, the default)")
F=aquakin.fisher_information(R,aquakin.Experiment(C0,t,1e-8,observed_species=["P"]),["r.k"],free_ic=aquakin.FreeICConfig(["X"]))
print("  identifiability relative std got",aquakin.identifiability(F).relative_std,"right inf, inf")
Y=1e-6*np.exp(-.5*np.asarray(t))+1e-8*np.random.default_rng(0).normal(size=10)
for tr in("none","positive_log"):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        f=aquakin.calibrate(R,C0,jnp.asarray(Y)[:,None],t,["r.k"],observed_species=["P"],loss="nll",sigma=1e-8,transforms={"r.k":tr},free_ic=aquakin.FreeICConfig(["X"],bounds=(1e-14,1e-6)),laplace=aquakin.LaplaceConfig(include_ic=True,method="gauss_newton"))
    print(f"  calibrate transform={tr}: k",f.params_named["r.k"],"std",f.params_named_std["r.k"],"| pool",f.ic_named,"ic std",f.ic_named_std,"| warnings",[str(x.message)[:140] for x in w])
