from lib import *
# equilibrium + seeds + pairs with davies etc.
exec(open("p4.py").read().split("S=\"\"\"")[0].split("from lib import *")[1].replace("print(P)","0;0 and print(P)"))
E="""
model: {name: eq}
species:
  - {name: Fe, units: %(uf)s, default_concentration: %(fe)s}
  - {name: P, units: g_P/m3, default_concentration: 10.0}
  - {name: Xp, units: g/m3, default_concentration: %(xp)s}
conditions: [{name: T, units: degC, default: 15}, {name: pH, default: 6.5}]
precipitation:
  activity_model: %(am)s
  ionic_strength_offset: 0.02
  minerals: [{name: stren, mode: equilibrium, pKsp: 26.4, dH_sp: -9000, solid: Xp, solid_molar_mass: 150820, ions: [{species: Fe, molar_mass: %(mf)s, count: 1, charge: 3},{species: P, molar_mass: 31000, count: 1, charge: 3, fraction: phosphate}]}]
reactions: [{name: relax, rate: "k*({Xeq_stren}-[Xp])", parameters: {k: {value: 100, units: 1/d}}, stoichiometry: {Xp: 1, Fe: %(sf)s, P: %(sp)s}}]
"""
def hand(fe,p,xp,model,T=288.15,pH=6.5,off=0.02):
    A=dh(T);h=10**-pH; Ks=K(26.4,-9000,T)
    def f(x):  # x mol/L solid formed
        cf=fe-x; cp=p-x
        I=off
        for _ in range(60):
            fp=specs("phosphate",h,T,A,1e-12,"none")[3][1]
            I=off+0.5*9*cf+0.5*9*cp*fp
        g=(lambda z:1.0) if model=="none" else (lambda z:10**(-A*z*z*(math.sqrt(I)/(1+math.sqrt(I))-0.3*I)))
        return math.log(cf*g(3)*cp*specs("phosphate",h,T,A,I,model)[3][2]/Ks)
    lo=-xp; hi=min(fe,p)*(1-1e-15)
    if f(lo+1e-30)<0: return -xp
    x=brentq(f,lo+1e-25,hi,xtol=1e-22,rtol=1e-15); return x
for am in ["none","davies"]:
  for fe,xp in [(0.3e-3,0),(1e-3,0),(1e-9,0),(1e-9,50/150820),(0.5e-3,100/150820)]:
    d=dict(am=am,uf="g/m3",mf=55845,fe=fe*55845,xp=xp*150820,sf=-55.845/150.82,sp=-31/150.82)
    m,ws=load(E%d); z=np.asarray(m.precipitation_equilibrium()); x=hand(fe,10/31000,xp,am)
    a=m._augment_conditions(m.default_concentrations(),m.default_parameters(),m.default_conditions().fields,0)
    print(am,fe,"lib",z,"hand",[(fe-x)*55845,10-31000*x,(xp+x)*150820],"Xeq",float(a["Xeq_stren"][0]),ws)
# gases
