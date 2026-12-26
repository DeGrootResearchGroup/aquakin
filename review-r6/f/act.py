exec(open("p1.py").read().split("@block")[0]); warnings.simplefilter("ignore")
from aquakin.core.ph_solver import debye_huckel_A
def M(act,extra="",mode="",model="davies",sp=""):
    return f"""
model: {{name: x, description: d}}
species:
  - {{name: Ca, units: mol/m3, default_concentration: 2}}
  - {{name: P, units: g_P/m3, default_concentration: 62}}
  - {{name: X, units: mol/m3, default_concentration: 1, phase: particulate}}
conditions: [{{name: T, units: K, default: 308.15}},{{name: pH, units: "-", default: 7.4}}{sp}]
precipitation:
  temperature_units: kelvin
  activity_model: {model}
  ionic_strength_offset: 0.1
  activities: [{act}]
  minerals:
    - {{name: cap, pKsp: 28.0, order: 2, solid: X, rate_constant: {{value: 1.0, units: 1/d}}, ions: [{{species: Ca, molar_mass: 1000, count: 3, charge: 2}},{{species: P, molar_mass: 30974, count: 2, charge: 3, fraction: phosphate}}], solid_molar_mass: 1000}}
reactions: [{{name: q, rate: "ka*{{aH2P}}*0+0*[Ca]", parameters: {{ka: {{value: 1.0}}}}, stoichiometry: {{P: -1}}}}]
"""
a1="{name: aH2P, species: P, molar_mass: 30974, charge: 1, fraction: dihydrogen_phosphate}"
for model in ("davies","none","debye_huckel"):
    m=load(M(a1+", {name: aHP, species: P, molar_mass: 30974, charge: 2, fraction: hydrogen_phosphate}, {name: aP, species: P, molar_mass: 30974, charge: 3, fraction: phosphate}, {name: aCa, species: Ca, molar_mass: 1000, charge: 2}",model=model))
    T=308.15;R=8.314462618; h=10**-7.4; K=[10**-p*np.exp(dH/R*(1/298.15-1/T)) for p,dH in ((2.16,-8000),(7.21,4200),(12.32,14700))]
    Ct=62/30974; Ca=2e-3
    DD=lambda h:h**3+K[0]*h*h+K[0]*K[1]*h+K[0]*K[1]*K[2]
    I=.1+.5*(4*Ca+9*Ct*K[0]*K[1]*K[2]/DD(h)); A=float(debye_huckel_A(T)); s=I**.5
    g=(lambda z:10**(-A*z*z*(s/(1+s)-.3*I))) if model=="davies" else (lambda z:1.) if model=="none" else (lambda z:10**(-A*z*z*s/(1+s)))
    # H3PO4 activity x: total= x + x K1/h/g1 + ...
    q=1+K[0]/h/g(1)+K[0]*K[1]/h**2/g(2)+K[0]*K[1]*K[2]/h**3/g(3); x=Ct/q
    mine=dict(aH2P=x*K[0]/h,aHP=x*K[0]*K[1]/h**2,aP=x*np.prod(K)/h**3,aCa=Ca*g(2)); mine["SI_cap"]=3*np.log10(mine["aCa"])+2*np.log10(mine["aP"])+28
    d=m.derived_condition_fn(m.default_concentrations(),m.default_parameters(),{"T":jnp.array([T]),"pH":jnp.array([7.4])},0)
    print(model,{k:(float(d[k]),float(v)) for k,v in mine.items()})
print(np.asarray(m.compute_stoich(m.default_parameters())))
for lab,a,sp in (("dup cond",a1+", {name: T, species: Ca, molar_mass: 1000, charge: 2}",""),("clash SI",a1+", {name: SI_cap, species: Ca, molar_mass: 1000, charge: 2}",""),("clash own cond",a1,",{name: aH2P, units: '-', default: 1}"),("clash param",a1.replace("aH2P","ka")+","+a1,""),("bad charge",a1.replace("charge: 1","charge: 3"),"")):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=load(M(a,sp=sp)); print(lab,"ACCEPTED",[str(x.message)[:200] for x in w if "ile <" not in str(x.message)])
        except Exception as e: print(lab,"refused",str(e).replace("\n"," ")[-220:])
