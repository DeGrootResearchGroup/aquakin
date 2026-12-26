from lib import *
from scipy.optimize import brentq
def dh(T,): 
    # Debye-Huckel A via library-independent dielectric (Malmberg-Maryott)
    t=T-273.15; eps=87.740-0.40008*t+9.398e-4*t**2-1.410e-6*t**3
    return 1.82483e6*(eps*T)**-1.5
R=8.314462618
def K(pk,dH,T): return 10**-pk*math.exp(dH/R*(1/298.15-1/T))
def fr(sys,h,T,g=lambda z:1.0):
    if sys=="carbonate":
        k1=K(*C1,T)/(g(1)); k2=K(10.33,14900,T)/(g(4)/g(1))  # activity h
        a=[1,k1/h,k1*k2/h**2]; s=sum(a); return a[2]/s
from aquakin.core.ph_solver import _PK_BASE as P, debye_huckel_A, equilibrium_constants
print(P); print("A", dh(298.15), float(debye_huckel_A(298.15)), dh(283.15), float(debye_huckel_A(283.15)))
# general: activities -> concentrations of system species relative to neutral acid
def specs(sysname,h,T,A,I,model):
    def g(z):
        if model=="none": return 1.0
        s=math.sqrt(I)
        return 10**(-A*z*z*(s/(1+s)-0.3*I)) if model=="davies" else 10**(-A*z*z*s/(1+s))
    tab={"carbonate":(["co3_1","co3_2"],[0,-1,-2]),"phosphate":(["po4_1","po4_2","po4_3"],[0,-1,-2,-3]),"ammonia":(["nh"],[1,0]),"acetate":(["ac"],[0,-1]),"sulfide":(["s_1","s_2"],[0,-1,-2])}
    ks,z=tab[sysname]; a=[1.0]
    for k in ks: a.append(a[-1]*K(*P[k],T)/h)
    c=[ai/g(abs(zi)) for ai,zi in zip(a,z)]; s=sum(c)
    return [(zi,ci/s,ai/s) for zi,ci,ai in zip(z,c,a)]  # charge, conc fraction, activity fraction
def ph(tot,strong,T,model,strongI):
    A=dh(T) if model!="none" else 0
    def f(x,I):
        h=10**-x
        def g(z):
            if model=="none": return 1
            s=math.sqrt(I); return 10**(-A*z*z*((s/(1+s)-(0.3*I if model=="davies" else 0))))
        net=strong + h/g(1) - K(*P["w"],T)/h/g(1); II=strongI+0.5*(h/g(1)+K(*P["w"],T)/h/g(1))
        for k,c in tot.items():
            for z,fc,_ in specs(k,h,T,A,I,model): net+=z*c*fc; II+=0.5*z*z*c*fc
        return net,II
    I=0.01
    for _ in range(200):
        x=brentq(lambda x:f(x,I)[0],-1,16,xtol=1e-14); I=f(x,I)[1]
    return x,I
S="""
model: {name: sp}
species:
  - {name: IC, units: mol/m3, default_concentration: 6.0}
  - {name: NH, units: g_N/m3, default_concentration: 70.0}
  - {name: PO, units: g_P/m3, default_concentration: 62.0}
  - {name: Ac, units: g_COD/m3, default_concentration: 320.0}
  - {name: HS, units: g_S/m3, default_concentration: 16.0}
  - {name: Na, units: g/m3, default_concentration: 230.0}
  - {name: SO4, units: g_S/m3, default_concentration: 32.0}
conditions: [{name: T, units: %s, default: %s}]
speciation:
  temperature_units: %s
  activity_model: %s
  ionic_strength_field: I_aq
  z_cation_eq: 0.003
  totals: {carbonate: {species: IC, molar_mass: 1000}, ammonia: {species: NH, molar_mass: 14000}, phosphate: {species: PO, molar_mass: 31000}, acetate: {species: Ac, molar_mass: 64000}, sulfide: {species: HS, molar_mass: 32000}}
  strong_anions: [{species: SO4, molar_mass: 32000, charge: 2}]
  strong_cations: [{species: Na, molar_mass: 23000, charge: 1}]
reactions: [{name: r, rate: "k*{pH}", parameters: {k: {value: 1, units: 1/d}}, stoichiometry: {IC: 1}}]
"""
for model in ["none","davies","debye_huckel"]:
  for (u,t,tu,Tk) in [("degC",35,"celsius",308.15),("K",283.15,"kelvin",283.15)]:
    m,ws=load(S%(u,t,tu,model))
    a=m._augment_conditions(m.default_concentrations(),m.default_parameters(),m.default_conditions().fields,0)
    tot={"carbonate":6e-3,"ammonia":5e-3,"phosphate":2e-3,"acetate":5e-3,"sulfide":5e-4}
    x,I=ph(tot,0.003+0.01-0.002,Tk,model,0.5*(0.01+4*0.001))
    x2,I2=ph(tot,0.003+0.01-0.002,Tk,model,0.5*(0.01+4*0.001+0.003))
    print(model,u,"lib",float(a["pH"][0]),float(a["I_aq"][0]),"hand",x,I,"(z offset in I:",x2,I2,")",dc(m)[0],ws)
