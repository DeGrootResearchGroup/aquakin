import aquakin, numpy as np
from scipy.optimize import brentq
m=aquakin.load_model_from_file("iron.yaml")
print("unit problems:",m.check_units(),"| conservation problems:",m.check_conservation()); print(aquakin.units_coverage(m))
# ---- fit both jars together, each jar's start fitted too
J={6.7:"jar_pH6.7.csv",7.1:"jar_pH7.1.csv"}
D=[np.genfromtxt(f,delimiter=",",names=True) for f in J.values()]
fit=aquakin.calibrate(aquakin.BatchReactor(m,m.default_conditions()),
    [m.concentrations({"pH":p,"FeII":d["FeII_mg_per_L"][0]}) for p,d in zip(J,D)],
    [d["FeII_mg_per_L"] for d in D],[d["time_min"] for d in D],["k"],observed_species=["FeII"],time_unit="min",
    loss="nll",sigma="estimate",free_ic=aquakin.FreeICConfig(["FeII"],bounds=(1,10)),
    laplace=aquakin.LaplaceConfig(method="gauss_newton",include_ic=True))
assert fit.converged
k=fit.params_named["k"]; lo,hi=fit.intervals()["k"]
print(f"k20 = {k:.3e} +/- {fit.params_named_std['k']:.1e} L3/mol3/s, 95% {lo:.2e}-{hi:.2e}; noise {fit.sigma_estimate[0]:.3f} mg/L; C0 {fit.ic_named}")
KH=1.38e-3  # mol O2/L/atm, 20 C
print(f"literature 8e13 /atm/min = {8e13/60/KH:.2e} L3/mol3/s; fitted/literature = {k/(8e13/60/KH):.2f}; fitted in literature units = {k*60*KH:.2e} L2/mol2/atm/min")
# ---- basins
tight=aquakin.SolverSettings(rtol=1e-9)
full={"FeII":4.0,"O2":9.0,"Alk":100.0,"pH":7.0}; C0=m.concentrations(full)
for Tc in (20,10):
    T=Tc+273.15; cond=m.default_conditions().with_(T=T)
    pKw=4470.99/T-6.0875+0.01706*T
    k1=k*np.exp(-11546.8*(1/T-1/293.15))*9/31998*10**(2*(7-pKw))*60
    guess={"plug":np.log(4/.3)/k1,1:(4/.3-1)/k1,3:3*((4/.3)**(1/3)-1)/k1}
    print(f"--- {Tc} C  pKw {pKw:.3f}  first-order rate {k1:.3e} 1/min, half-life {np.log(2)/k1:.1f} min")
    def outlet(kind,tau):
        if kind=="plug":  # 1 m/s-basin of length tau seconds
            return aquakin.PlugFlowReactor(m,cond,n_points=2,length=tau*60,velocity=1.0,settings=tight).solve(C0,params=fit.params)
        return aquakin.TanksInSeries(m,cond,n_tanks=kind,residence_time=tau*60,settings=tight).steady_state(full,params=fit.params,tol=1e-12)
    for kind,g in guess.items():
        tau=brentq(lambda x: float(outlet(kind,x).final_named(["FeII"])["FeII"])-0.3,0.95*g,1.05*g,xtol=g*1e-5)
        e=outlet(kind,tau).final_named()
        print(f"{kind}: {tau:.1f} min = {tau/60:.2f} h (95% {tau*k/hi:.0f}-{tau*k/lo:.0f} min; hand calc {g:.1f}); Fe {e['FeII']:.4f} O2 used {e['O2_supplied']+9-e['O2']:.3f}, Alk used {100-e['Alk']:.3f} mg CaCO3/L, Fe(OH)3 {e['FeOH3']:.2f} mg/L")
