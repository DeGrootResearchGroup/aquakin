"""Ozone contactor: residual, CT, bromate. Run: python final.py"""
import aquakin, jax.numpy as jnp, numpy as np
O3, BR, BRO3 = 47.998e3, 79.904e6, 127.90e6      # mg/mol, ug/mol, ug/mol
TAU, N, HL, RCT, DEMAND = 840.0, 5, 540.0, 2e-8, 0.4
DOC, ALK, BRO = 1.9, 140/50e3, 110/BR
m = aquakin.load_model_from_file("my_water.yaml")
ozone = ["O3_Br_direct.k1","O3_OBr_oxidation.k2","O3_OBr_reduction.k_red","O3_BrO2_oxidation.k3"]
p0 = m.default_parameters(); ix = {n:i for i,n in enumerate(m.parameters)}
COLD = {n: float(p0[ix[n]])*np.exp(-37e3/8.314*(1/285.15-1/293.15)) for n in ozone} | {"pKa_HOBr": 8.9}

def ct_total(pH=7.9):
    h=10**-pH; k1,k2=10**-6.3,10**-10.3; d=h*h+h*k1+k1*k2
    return ALK/((h*k1+2*k1*k2)/d)
CT_ = ct_total()                                  # acid dosed in a closed system: C_T unchanged
def feed(o3): return m.concentrations({"O3":o3/O3,"Br-":BRO,"C_T":CT_}, base="zero")
def cond(pH): return m.default_conditions().with_(pH=pH, OH_scavenging=2.5e4*DOC)

def bench(pars, pH, o3=1.6):
    s = aquakin.BatchReactor(m,cond(pH)).solve(feed(o3),t_span=(0.,540.),t_eval=jnp.linspace(0,540,10),params=pars)
    c = np.asarray(s.C_named("O3")); oh=np.asarray(s.C_named("OH"))
    return np.log(c[0]/c[-1])/540, float(np.mean(oh[1:]/c[1:]))

def tuned(over, pH, hl=HL, rct=RCT):
    """Set k_O3 and k_make so a simulated bench batch has this half-life and Rct."""
    k, mk = np.log(2)/hl, 1.5e-3
    for _ in range(5):
        pars = m.parameter_values({**over,"k_O3":k,"k_make":mk})
        kk, r = bench(pars,pH); k += np.log(2)/hl-kk; mk *= rct/r
    return pars

def tis(pars, pH, dose, oh_in=0.):
    C=feed(dose-DEMAND); C=C.at[m.species_index["OH"]].set(oh_in)
    s=aquakin.TanksInSeries(m,cond(pH),n_tanks=N,residence_time=TAU).steady_state(C,params=pars)
    prof=np.asarray(s.profile_named("O3"))[0]*O3
    return prof[-1], prof.sum()*TAU/60/N, prof[-1]*0.4865*TAU/60, float(s.C_named("BrO3-")[0])*BRO3
def pfr(pars, pH, dose):
    s=aquakin.PlugFlowReactor(m,cond(pH),n_points=141,length=TAU,velocity=1.).solve(feed(dose-DEMAND),params=pars)
    c=np.asarray(s.C_named("O3"))*O3
    return c[-1], np.trapezoid(c,np.asarray(s.x))/60, c[-1]*TAU/60, float(s.C_named("BrO3-")[-1])*BRO3
def show(t,f):
    print(t); print("  dose  O3out  CTint  CT10  BrO3")
    for d in (1.,1.5,2.,2.5): print("  %.1f  %5.3f %6.2f %6.2f %6.2f"%(d,*f(d)))
if __name__=="__main__":
    base=tuned(COLD,7.9); print("k_O3,k_make",base[ix["k_O3"]],base[ix["k_make"]],"bench k,Rct",bench(base,7.9),"C_T",CT_)
    show("BASE 12C, 5 tanks",lambda d:tis(base,7.9,d)); show("BASE 12C, plug flow",lambda d:pfr(base,7.9,d))
    show("+ OH burst from initial demand (0.5 OH/O3)",lambda d:tis(base,7.9,d,0.5*DEMAND/O3))
    w=tuned({},7.9); show("Published 20-25C constants, 5 tanks",lambda d:tis(w,7.9,d))
    w=tuned({**COLD,"k_CO3_sink":0.},7.9); show("12C, no DOC sink for CO3 radical",lambda d:tis(w,7.9,d))
    w=tuned(COLD,7.9,rct=1e-8); show("12C, Rct 1e-8",lambda d:tis(w,7.9,d))
    for t,h,r in (("same half-life, same Rct",9,2e-8),("half-life 18, Rct 0.8e-8",18,.8e-8)):
        w=tuned(COLD,6.8,h*60,r); show("pH 6.8 "+t,lambda d:tis(w,6.8,d))
        print("  plug flow at 2.0:",pfr(w,6.8,2.))
