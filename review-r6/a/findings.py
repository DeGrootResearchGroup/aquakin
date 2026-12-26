from lib import *
from aquakin.plant import Plant, CSTRUnit, Aeration
from aquakin.plant.influent import InfluentSeries
def H(s): print("\n###",s)
H("A mixed 1/day and 1/h: model.time_unit")
Q="""
model: {name: mix}
species: [{name: S, units: g/m3, default_concentration: 10.0}]
parameters: {k1: {value: 1.0, units: %s}, k2: {value: 0.1, units: 1/h}}
reactions: [{name: a, rate: "k1*[S]", stoichiometry: {S: -1}}, {name: b, rate: "k2*[S]", stoichiometry: {S: -1}}]
"""
for u in ("1/d","1/day"):
    m,ws=load(Q%u); s=aquakin.BatchReactor(m,m.default_conditions()).solve(m.default_concentrations(),t_span=(0.,12.))
    print(u,"time_unit",m.time_unit,"check_units",m.check_units(),"S after 12 h",float(s.C[-1,0]),"right",10*math.exp(-(1/24+.1)*12))
H("B N2 credit masks a wrong COD balance: nitrate in g NO3/m3, coefficient left in g N")
gN=14/62
q="""
model: {name: dn}
species:
  - {name: SS, units: g_COD/m3, composition: {COD: 1.0}}
  - {name: NO3, units: g/m3, composition: {COD: %r, N: %r}, nitrogen_form: oxidized}
  - {name: XB, units: g_COD/m3, composition: {COD: 1.0}}
parameters: {mu: {value: 1, units: 1/d}}
reactions: [{name: denit, rate: "mu*[XB]", stoichiometry: {SS: -2, XB: 1, NO3: -0.35}}]
"""%(-64/14*gN,gN)
m,_=load(q); print("coefficient -0.35 g NO3 (right -1.55): COD findings",m.check_conservation(quantities=["COD"]),"N",m.check_nitrogen())
H("C gases: molar_mass 1000x off, no warning")
g="""
model: {name: g}
species: [{name: SO, units: g_O2/m3}, {name: SN2, units: g_N/m3}]
conditions: [{name: T, units: K, default: 293.15}]
parameters: {k: {value: 0.0, units: 1/d}}
gases: {temperature_units: kelvin, species: {SN2: {gas: N2, molar_mass: %s}}}
reactions: [{name: r, rate: "k*[SO]", stoichiometry: {SO: -1}}]
"""
from aquakin.core.gases import saturation
for mm in (28000,28):
    m,ws=load(g%mm); print("molar_mass",mm,"saturation with air at 20 C (g N/m3)",float(saturation(m.gases.entries[0],293.15,0.7808*(101325-2339))),"warnings",ws)
    with warnings.catch_warnings(record=True) as w2:
        warnings.simplefilter("always")
        pl=Plant("p",time_unit="d"); pl.add_unit(CSTRUnit("t",m,volume=100.0,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(kla=100.0,species="SO",do_sat=9.0,stripped="model")))
        pl.add_influent("in",InfluentSeries.constant(m,Q=100.0,SN2=20.0),to="t.in"); ss=pl.steady_state(); print("   aerated tank: state",np.asarray(ss.state),[str(x.message)[:120] for x in w2])
H("D wrong ion charge for the fraction")
Z="""
model: {name: st}
species: [{name: Mg, units: mol/m3, default_concentration: 4}, {name: NH, units: mol/m3, default_concentration: 20}, {name: P, units: mol/m3, default_concentration: 3}, {name: X, units: mol/m3, default_concentration: 1}]
conditions: [{name: T, units: degC, default: 25}, {name: pH, default: 7.5}]
precipitation:
  activity_model: davies
  ionic_strength_offset: 0.1
  minerals: [{name: s, pKsp: 13.26, order: 3, solid: X, rate_constant: {value: 1, units: 1/d}, ions: [{species: Mg, molar_mass: 1000, count: 1, charge: 2},{species: NH, molar_mass: 1000, count: 1, charge: 1, fraction: ammonia},{species: P, molar_mass: 1000, count: 1, charge: %s, fraction: phosphate}]}]
"""
for c in (3,1):
    m,ws=load(Z%c); a=m._augment_conditions(m.default_concentrations(),m.default_parameters(),m.default_conditions().fields,0); print("charge",c,"SI",float(a["SI_s"][0]),"dX/dt",dc(m)[3],ws)
H("E parameter set over a variant's own value / unit / theta parameter")
v="model: {name: my, extends: asm3}\n"
m,ws=load(v+"parameters: {muA: {value: 0.55}}"); print("file alone muA",float(m.default_parameters()[m.param_index['muA']]))
m,ws=load(v+"parameters: {muA: {value: 0.55}}",parameter_set="koch_2000"); print("with koch_2000 muA",float(m.default_parameters()[m.param_index['muA']]),"warnings",ws)
m,ws=load(v+"parameters: {th: {value: 1.05, units: '-'}, muH: {temperature: {theta: th}}}",parameter_set="koch_2000"); print("theta by parameter kept?",m.temperature_theta_params,ws)
H("F theta given as the exponent constant 0.07; Ea in kJ/mol")
t="""
model: {name: t}
species: [{name: A, units: g/m3, default_concentration: 1.0}]
conditions: [{name: T, units: degC, default: 20}]
parameters: {k: {value: 1.0, units: 1/d%s}%s}
reactions: [{name: r, rate: "%s*[A]", stoichiometry: {A: -1}}]
"""
m,ws=load(t%(", temperature: {theta: 0.07, ref_T: 20}","","k")); print("theta 0.07: k at 25, 10 C",-dc(m,T=25)[0],-dc(m,T=10)[0],"right",math.exp(.35),math.exp(-.7),ws,m.check_units())
m,ws=load(t%("",", Ea: {value: 50, units: kJ/mol}","arrhenius(k,Ea)")); print("Ea 50 kJ/mol: factor",-dc(m)[0],"right",math.exp(-50000/8.314462618/293.15),ws,m.check_units(),aquakin.units_coverage(m))
H("G strong ion listed twice")
