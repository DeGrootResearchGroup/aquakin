from lib import *
def T(units='K',default='293.15',param='k: {value: 0.1, units: 1/d, temperature: {theta: 1.07, ref_T: 293.15}}',rate='k*[A]',conds=None,rx='',extra='',local='',name='T'):
    conds = conds if conds is not None else f"[{{name: {name}, units: {units}, default: {default}}}]"
    return f"""
model: {{name: tt}}
species: [{{name: A, units: g/m3, default_concentration: 2.0}}, {{name: B, units: g/m3}}]
conditions: {conds}
parameters: {{{param}}}
{extra}
reactions:
  - name: r
    rate: "{rate}"
    {local}
    stoichiometry: {{A: -1, B: 1}}
{rx}
"""
f=lambda m:(dc(m)[1],)
def at(*Ts,name="T"): return lambda m:[float(dc(m,**{name:t})[1]) for t in Ts]
show("K",T(),at(293.15,283.15)); print("   hand",.2,.2*1.07**-10)
show("degC",T('degC','20','k: {value: 0.1, units: 1/d, temperature: {theta: 1.07, ref_T: 20}}'),at(20,10))
show("C lower",T("c",'20','k: {value: 0.1, units: 1/d, temperature: {theta: 1.07, ref_T: 20}}'),at(20,10))
show("degF",T('degF','68','k: {value: 0.1, units: 1/d, temperature: {theta: 1.07, ref_T: 68}}'),at(68,50))
show("no unit",T("''"),at(293.15))
show("T unit mg/L",T("mg/L"),at(293.15))
show("inline theta wrong scale",T(rate='k*1.07**({T}-20)*[A]',param='k: {value: 0.1, units: 1/d}'),lambda m:(dc(m)[1],m.check_units()))
show("inline theta undeclared unit",T(units="''",rate='k*1.07**({T}-20)*[A]',param='k: {value: 0.1, units: 1/d}',default='20'),lambda m:(dc(m)[1],m.check_units()))
show("cond Temp inline wrong",T(rate='k*1.07**({Temp}-20)*[A]',param='k: {value: 0.1, units: 1/d}',conds="[{name: Temp, default: 293.15}]"),lambda m:(dc(m)[1],m.check_units()))
show("theta misspelt 'Theta'",T(param='k: {value: 0.1, units: 1/d, temperature: {Theta: 1.07, ref_T: 293.15}}'),f)
show("theta 7%",T(param='k: {value: 0.1, units: 1/d, temperature: {theta: 0.07, ref_T: 293.15}}'),at(293.15,283.15))
show("theta<->exp const",T(param='k: {value: 0.1, units: 1/d, temperature: {theta: 0.069, ref_T: 293.15}}'),lambda m:(at(283.15)(m),m.check_units()))
show("arrhenius K",T(rate='arrhenius(A0,Ea)*[A]',param='A0: {value: 1.0e10, units: 1/d}, Ea: {value: 50000, units: J/mol}'),at(293.15)); print("   hand",2*1e10*math.exp(-50000/8.314462618/293.15))
show("arrhenius degC",T('degC','20',rate='arrhenius(A0,Ea)*[A]',param='A0: {value: 1.0e10, units: 1/d}, Ea: {value: 50000, units: J/mol}'),at(20))
show("arrhenius kJ",T(rate='arrhenius(A0,Ea)*[A]',param='A0: {value: 1.0e10, units: 1/d}, Ea: {value: 50, units: kJ/mol}'),lambda m:(at(293.15)(m),m.check_units()))
show("arrhenius in expression degC",T('degC','20',rate='ka*[A]',extra="expressions: {ka: 'arrhenius(A0,Ea)'}",param='A0: {value: 1.0e10, units: 1/d}, Ea: {value: 50000, units: J/mol}'),at(20))
show("two T fields",T(conds="[{name: T, units: K, default: 293.15},{name: Tb, units: degC, default: 20}]",param='k: {value: 0.1, units: 1/d, temperature: {theta: 1.07, ref_T: 20, condition: Tb}}'),at(20,10,name="Tb"))
show("theta param local vs global",T(param='k: {value: 0.1, units: 1/d}, th: {value: 1.05, units: "-"}',local="parameters: {kl: {value: 0.1, units: 1/d, temperature: {theta: th, ref_T: 293.15}}}",rate='kl*[A]'),at(293.15,283.15)); print("  hand",.2*1.05**-10)
show("corrected yield",T(param='k: {value: 0.1, units: 1/d}, Y: {value: 0.5, units: "-", temperature: {theta: 1.05, ref_T: 293.15}}',rx="  - {name: s, rate: 'k*[A]', stoichiometry: {B: Y}}"),at(293.15,283.15))
show("corr in rate+stoich",T(param='k: {value: 0.1, units: 1/d, temperature: {theta: 1.07, ref_T: 293.15}}',rx="  - {name: s, rate: 'k*[A]', stoichiometry: {B: k}}"),at(283.15))
show("T condition named temp default missing",T(conds="[{name: T, units: K}]"),at(293.15))
show("species named T",T(conds="[]",param='k: {value: 0.1, units: 1/d}').replace("name: B","name: T").replace("B: 1","T: 1"),f)
show("param named monod",T(param='monod: {value: 0.1, units: 1/d}',rate='monod*[A]'),f)
show("param & species same name, forgot bracket",T(param='A: {value: 0.1, units: g/m3}, k: {value: 1, units: 1/d}',rate='k*A'),lambda m:(dc(m),m.check_units()))
show("cond pH_switch",T(conds="[{name: pH, default: 7}]",param='k: {value: 0.1, units: 1/d}',rate='k*pH_switch(9.25)*[A]'),lambda m:(dc(m)[1],dc(m,pH=9.25)[1]))
show("cond ph lower",T(conds="[{name: ph, default: 7}]",param='k: {value: 0.1, units: 1/d}',rate='k*pH_switch(9.25)*[A]'),f)
show("pH_inhibit swapped params",T(conds="[{name: pH, default: 6.4}]",param='k: {value: 0.1, units: 1/d}, a: {value: 6}, b: {value: 7}',rate='k*pH_inhibit(b,a)*[A]'),lambda m:(dc(m)[1]))
show("pH_inhibit right params",T(conds="[{name: pH, default: 6.4}]",param='k: {value: 0.1, units: 1/d}, a: {value: 6}, b: {value: 7}',rate='k*pH_inhibit(a,b)*[A]'),lambda m:(dc(m)[1]))
show("pH default omitted",T(conds="[{name: pH}]",param='k: {value: 0.1, units: 1/d}',rate='k*pH_switch(9.25)*[A]'),f)
show("unused param",T(param='k: {value: 0.1, units: 1/d, temperature: {theta: 1.07, ref_T: 293.15}}, k2: {value: 3, units: 1/d}'),f)
show("unused species in bracket w/ minus",T(rate='k*[A-B]'),f)
show("multi-line folded",T(rate='k*[A]')+"\n",f)
show("limiter bool",T(extra="positivity_limiter: true"),f)
show("limiter 0",T(extra="positivity_limiter: {threshold: 0}"),f)
show("clip 'no'",T(extra="clip_negative_states: no"),lambda m:m.clip_negative_states)
show("clip 'yes'",T(extra="clip_negative_states: yes"),lambda m:m.clip_negative_states)
show("clip 1",T(extra="clip_negative_states: 1"),lambda m:m.clip_negative_states)
show("mixed day/h",T(param='k: {value: 0.1, units: 1/day, temperature: {theta: 1.07, ref_T: 293.15}}, k2: {value: 3, units: 1/h}',rate='k*[A]+k2*[A]'),lambda m:(m.time_unit,m.check_units(),aquakin.units_coverage(m)))
show("mixed d/h",T(param='k: {value: 0.1, units: 1/d, temperature: {theta: 1.07, ref_T: 293.15}}, k2: {value: 3, units: 1/h}',rate='k*[A]+k2*[A]'),lambda m:(m.time_unit,m.check_units()))
