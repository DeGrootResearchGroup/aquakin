from lib import *
exec(open("p4.py").read().split("S=\"\"\"")[0].split("from lib import *")[1].replace("print(P)","0;0 and print(P)"))
from scipy.optimize import fsolve
def aug(m,C=None,**c):
    C=m.default_concentrations() if C is None else jnp.asarray(C,float)
    cc=m.default_conditions(); cc=cc.with_(**c) if c else cc
    a=m._augment_conditions(C,m.default_parameters(),cc.fields,0); return {k:float(v[0]) for k,v in a.items()}
S="""
model: {name: pr}
species:
  - {name: Ca, units: g/m3, default_concentration: 120.234}
  - {name: Mg, units: mol/m3, default_concentration: 4.0}
  - {name: IC, units: g_C/m3, default_concentration: 60.055}
  - {name: NH, units: mol/m3, default_concentration: 20.0}
  - {name: P, units: mol/L, default_concentration: 3.0e-3}
  - {name: Xs, units: g/m3, default_concentration: 2.0}
  - {name: Xh, units: mol/m3, default_concentration: 0.5}
  - {name: Xc, units: g/m3, default_concentration: 5.0}
conditions: [{name: T, units: degC, default: 25}, {name: pH, default: 8.0}]
precipitation:
  temperature_units: celsius
  activity_model: %(am)s
  ionic_strength_offset: 0.05
  minerals:
    - {name: struv, pKsp: 13.26, order: 3, dH_sp: 23000, solid: Xs, solid_molar_mass: 245410, rate_constant: {value: 10, units: 1/d}, ions: [{species: Mg, molar_mass: 1000, count: 1, charge: 2},{species: NH, molar_mass: 1000, count: 1, charge: 1, fraction: ammonia},{species: P, molar_mass: 1, count: 1, charge: %(cp)s, fraction: phosphate}]}
    - {name: hap, pKsp: 57.5, order: 1.5, solid: Xh, solid_molar_mass: 1000, supersaturation_form: bounded, rate_constant: {value: 2, units: 1/d}, ions: [{species: Ca, molar_mass: 40078, count: 5, charge: 2},{species: P, molar_mass: 1, count: 3, charge: %(cp)s, fraction: phosphate},{fraction: hydroxide, count: 1, charge: 1}]}
    - {name: cal, pKsp: 8.48, order: 2, solid: Xc, solid_molar_mass: 100090, rate_constant: {value: 1, units: 1/d}, ions: [{species: Ca, molar_mass: 40078, count: 1, charge: 2},{species: IC, molar_mass: 12011, count: 1, charge: 2, fraction: carbonate}]}
  activities: [{name: aP1, species: P, molar_mass: 1, charge: 1, fraction: dihydrogen_phosphate},{name: aHCO3, species: IC, molar_mass: 12011, charge: 1, fraction: bicarbonate}]
%(pairs)s
"""
def gfun(I,A,model):
    def g(z):
        if model=="none": return 1.0
        s=math.sqrt(I); return 10**(-A*z*z*(s/(1+s)-(0.3*I if model=="davies" else 0)))
    return g
def hand(model,T,pH,ca=3e-3,mg=4e-3,ic=5e-3,nh=20e-3,p=3e-3,off=0.05,lib_ic=True):
    A=dh(T); h=10**-pH
    I0=off+0.5*4*ca+0.5*4*mg
    # library's documented I: mineral ions only; self consistent w/ fractions at given I vs thermodynamic
    tp=[x for x in specs("phosphate",h,T,A,1e-12,"none")]; tc=specs("carbonate",h,T,A,1e-12,"none"); tn=specs("ammonia",h,T,A,1e-12,"none")
    I=I0+0.5*9*p*tp[3][1]+0.5*4*ic*tc[2][1]+0.5*nh*tn[0][1]
    g=gfun(I,A,model)
    P3=specs("phosphate",h,T,A,I,model); C3=specs("carbonate",h,T,A,I,model); N=specs("ammonia",h,T,A,I,model)
    aCa=ca*g(2);aMg=mg*g(2);aP=p*P3[3][2];aC=ic*C3[2][2];aN=nh*N[0][2]; aOH=K(*P["w"],T)/h
    v=math.log(10)
    ks=K(13.26,23000,T)
    SI=(math.log10(aMg*aN*aP/ks), 5*math.log10(aCa)+3*math.log10(aP)+math.log10(aOH)+57.5, math.log10(aCa*aC)+8.48)
    Om=[10**(s/n)for s,n in zip(SI,(3,9,2))]
    Rs=(Om[0]-1); Rh=(Om[1]-1)/(Om[1]+1); Rc=(Om[2]-1)
    return dict(SI_struv=SI[0],R_struv=np.sign(Rs)*abs(Rs)**3,SI_hap=SI[1],R_hap=Rh,SI_cal=SI[2],R_cal=np.sign(Rc)*Rc**2,aP1=p*P3[1][2],aHCO3=ic*C3[1][2])
for model in ["none","davies","debye_huckel"]:
    m,ws=load(S%dict(am=model,cp=3,pairs="")); 
    for T,pH in [(25,8.0),(10,7.1),(35,9.3)]:
        L=aug(m,T=T,pH=pH); H=hand(model,T+273.15,pH)
        print(model,T,pH,"max rel diff",max(abs(L[k]-H[k])/abs(H[k]) for k in H),{k:round(L[k],4) for k in H if k[:2]=="SI"},{k:round(H[k],4) for k in H if k[:2]=="SI"})
    if model=="none":
        print(ws,m.reaction_names); st=np.asarray(m.compute_stoich(m.default_parameters())); print(m.species); print(st)
        # hand: 1 g struvite: 1/245.41 mol -> Mg mol/m3 = 1/245.41, P mol/L=1/245410
        print("hand struv",-1/245.41,-1/245410, "hap: Ca g",5*40.078,"P mol/L",3e-3,"cal",-40.078/100.09,-12.011/100.09)
for cp in [3,1,2]:
    m,ws=load(S%dict(am="davies",cp=cp,pairs="")); L=aug(m); print("phosphate charge",cp,"->",{k:round(L[k],3) for k in L if k[:2] in("SI","R_")},ws)
print("=== pairs")
pairs="  ion_pairs: {components: {Ca: {species: Ca, molar_mass: 40078}, Mg: {species: Mg, molar_mass: 1000}, carbonate: {species: IC, molar_mass: 12011}, phosphate: {species: P, molar_mass: 1}}, pairs: [CaCO3, CaHCO3, CaOH, CaHPO4, CaH2PO4, CaPO4, MgPO4, MgHPO4, MgH2PO4, MgOH]}\n"
LK=dict(CaCO3=(3.2,16e3,'Ca','c',2),CaHCO3=(1.27,-9.2e3,'Ca','c',1),CaOH=(1.3,8.3e3,'Ca','o',1),CaHPO4=(2.66,-18e3,'Ca','p',2),CaH2PO4=(1.35,-24e3,'Ca','p',1),CaPO4=(6.46,12970.4,'Ca','p',3),MgPO4=(4.8,0,'Mg','p',3),MgHPO4=(2.91,0,'Mg','p',2),MgH2PO4=(.45,0,'Mg','p',1),MgOH=(2.56,0,'Mg','o',1))
for T,pH in [(25,8.0),(10,7.1),(35,9.3)]:
    m,ws=load(S%dict(am="none",cp=3,pairs=pairs)); L=aug(m,T=T,pH=pH)
    Tk=T+273.15;h=10**-pH
    pc=specs("phosphate",h,Tk,0,0,"none");cc=specs("carbonate",h,Tk,0,0,"none");oh=K(*P["w"],Tk)/h
    def res(x):
        u=dict(zip(("Ca","Mg","c","p"),np.exp(x))); s=dict(u)
        for n,(lk,dH,M,l,z) in LK.items():
            a = oh if l=="o" else u[l]*(cc if l=="c" else pc)[z][1]
            c=10**lk*math.exp(dH/R*(1/298.15-1/Tk))*u[M]*a; s[M]+=c
            if l!="o": s[l]+=c
        return [math.log(s[k]/t) for k,t in zip(("Ca","Mg","c","p"),(3e-3,4e-3,5e-3,3e-3))]
    x=fsolve(res,np.log([3e-3,4e-3,5e-3,3e-3])-.3,xtol=1e-14); u=np.exp(x)
    H=hand("none",Tk,pH,ca=u[0],mg=u[1],ic=u[2],p=u[3]); print(T,pH,"pairs maxrel",max(abs(L[k]-H[k])/abs(H[k]) for k in H),{k:(round(L[k],4),round(H[k],4)) for k in H if k[:2]=="SI"})
print("=== name collision: hand-written reaction named <mineral>_precipitation beside rate_constant")
Z="""
model: {name: col}
species: [{name: Ca, units: mol/m3, default_concentration: 3}, {name: IC, units: mol/m3, default_concentration: 5}, {name: X, units: mol/m3, default_concentration: 1}]
conditions: [{name: T, units: degC, default: 25}, {name: pH, default: 8.0}]
precipitation:
  minerals: [{name: cal, pKsp: 8.48, order: 1, solid: X, rate_constant: {value: %s, units: 1/d}, ions: [{species: Ca, molar_mass: 1000, count: 1, charge: 2},{species: IC, molar_mass: 1000, count: 1, charge: 2, fraction: carbonate}]}]
%s
"""
show("auto k=10",Z%(10,""),lambda m:(dc(m),m.reaction_names,m.parameters))
show("own k=10",Z%(10,"reactions: [{name: cal_precipitation, rate: '0.001*{R_cal}', stoichiometry: {X: 1}}]"),lambda m:(dc(m),m.reaction_names,m.parameters))
p=w("zb.yaml",Z%(10,""))
show("extends: minerals list",f"model: {{name: d, extends: zb.yaml}}\nreactions: [{{name: cal_precipitation, parameters: {{k: {{value: 99}}}}}}]",lambda m:(dc(m),m.reaction_names))
show("extends: limiter","model: {name: d, extends: zb.yaml}\nremove: {species: [IC]}",lambda m:(dc(m)))
