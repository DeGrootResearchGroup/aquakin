# full-feature model: grads vs FD; override vs YAML; scalar vs kernel; time unit h/min/s vs d
from lib import *
import re
def full(tu="d",f=1.0,Y=0.6,KS=5.0,th=1.07,mu=4.0,ph="spec",extra="",fr=0.1,kp=2.0,T=288.15,pre=True):
    # f: days per unit -> rate consts multiplied by f
    spec = '''
speciation:
  temperature_field: T
  temperature_units: kelvin
  z_cation_eq: 3.0e-3
  activity_model: davies
  ionic_strength_field: I
  totals:
    carbonate: {species: S_IC, molar_mass: 12000}
    ammonia: {species: S_NH, molar_mass: 14000}
''' 
    prec=f'''
precipitation:
  pH_field: pH
  temperature_field: T
  temperature_units: kelvin
  activity_model: davies
  ionic_strength_field: I
  minerals:
    - name: calcite
      pKsp: 8.48
      dH_sp: -12000
      order: 2
      solid: X_cal
      solid_molar_mass: 100090
      rate_constant: {{value: {kp*f}, units: 1/{tu}}}
      ions:
        - {{species: S_Ca, molar_mass: 40078, count: 1, charge: 2}}
        - {{species: S_IC, molar_mass: 12011, count: 1, charge: 2, fraction: carbonate}}
'''
    return f'''
model: {{name: full, description: x}}
species:
  - {{name: S_S, units: g_COD/m3, default_concentration: 30.0, composition: {{COD: 1.0, N: 0.03}}}}
  - {{name: S_O, units: g_O2/m3, default_concentration: 6.0, composition: {{COD: -1.0}}}}
  - {{name: S_NH, units: g_N/m3, default_concentration: 20.0, composition: {{N: 1.0}}}}
  - {{name: X_H, units: g_COD/m3, default_concentration: 200.0, composition: {{COD: 1.0, N: 0.086}}}}
  - {{name: X_I, units: g_COD/m3, default_concentration: 2.0, composition: {{COD: 1.0, N: 0.06}}}}
  - {{name: S_IC, units: g_C/m3, default_concentration: 60.0, composition: {{}}}}
  - {{name: S_Ca, units: g/m3, default_concentration: 80.0, composition: {{}}}}
  - {{name: X_cal, units: g/m3, default_concentration: 5.0, composition: {{}}}}
conditions:
  - {{name: T, units: K, default: {T}}}
parameters:
  Y: {{value: {Y}, units: "-"}}
  th: {{value: {th}, units: "-"}}
  mu: {{value: {mu*f}, units: 1/{tu}, temperature: {{theta: th, ref_T: 293.15}}}}
  KS: {{value: {KS}, units: g_COD/m3}}
  KO: {{value: 0.2, units: g_O2/m3}}
  fr: {{value: {fr}, units: "-"}}
  pKx: {{value: 7.0, units: "-"}}
  b: {{value: {0.4*f}, units: 1/{tu}, temperature: {{theta: 1.04, ref_T: 293.15}}}}
  Tl: {{value: 280.0, units: K}}
  kC: {{value: 0.2, units: "-"}}
expressions:
  growth: "mu*monod([S_S],KS)*monod([S_O],KO)*pH_inhibit(5.0,pKx)*min(1,max(0,({{T}}-Tl)/20))*[X_H]"
positivity_limiter: {{threshold: 0.5, exclude: [X_cal]}}
clip_negative_states: true
reactions:
  - name: grow
    conserved_for: [COD, N]
    rate: growth
    stoichiometry: {{S_S: "-1/Y", X_H: 1, S_O: auto, S_NH: auto, S_IC: "kC*(1-Y)/Y"}}
  - name: decay
    rate: "b*[X_H]"
    conserved_for: [COD, N]
    stoichiometry: {{X_H: -1, X_I: fr, S_O: auto, S_NH: auto}}
{spec}
{prec if pre else ""}
{extra}'''
if __name__=="__main__":
    m,ws=load(full()); print(ws); print(m.parameters, m.time_unit)
    C=m.default_concentrations(); p=m.default_parameters(); c=m.default_conditions().fields
    r=m.rates(C,p,c,0); 
    k=m._rate_kernel; m._rate_kernel=None; r2=m.rates(C,p,c,0); m._rate_kernel=k
    print("rates",np.asarray(r),"scalar diff",np.max(np.abs(r-r2)/np.abs(r)))
    f=lambda C,p,T: m.dCdt(C,p,{"T":T},0)
    print("dCdt",np.asarray(f(C,p,c["T"])))
    J=jax.jacrev(f,argnums=(0,1,2))(C,p,c["T"]); Jf=jax.jacfwd(f,argnums=(0,1,2))(C,p,c["T"])
    for low in (0,1):
      CC=C if not low else C.at[1].set(0.2).at[0].set(0.3)
      J=jax.jacrev(f,argnums=(0,1,2))(CC,p,c["T"])
      for a,x in ((0,CC),(1,p),(2,c["T"])):
        for i in range(x.size):
            h=max(abs(float(x[i])),1e-3)*1e-5
            args=[CC,p,c["T"]]; args[a]=x.at[i].add(h); up=f(*args); args[a]=x.at[i].add(-h); dn=f(*args)
            fd=(up-dn)/(2*h); ad=J[a][:,i]
            e=float(jnp.max(jnp.abs(fd-ad)/(jnp.max(jnp.abs(fd))+1e-9)))
            if e>1e-5: print("GRAD",low,a,i,e,np.asarray(fd),np.asarray(ad))
    # override vs YAML
    for nm,kw,val in (("Y",dict(Y=.5),.5),("th",dict(th=1.12),1.12),("mu",dict(mu=3.),3.),("KS",dict(KS=9.),9.),("fr",dict(fr=.2),.2),("calcite_precipitation.k",dict(kp=5.),5.)):
        try:
            m2,_=load(full(**kw)); 
            a=dc(m2); b=dc(m,p=m.parameter_values({nm:val})); print(nm,np.max(np.abs(a-b)),np.max(np.abs(a-dc(m))))
        except Exception as e: print(nm,repr(e)[:300])
    m2,_=load(full(T=295.)); print("T",np.max(np.abs(dc(m2)-dc(m,T=295.))))
    print(m.summary())
    print(m.to_latex())
    print(m.petersen_matrix())
    print(m.check_units()); print(m.check_conservation())
