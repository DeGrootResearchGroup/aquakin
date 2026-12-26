from lib import *
w("base.yaml","""
model: {name: base, description: basedesc, references: [refA]}
parameters_reference: "Base source"
conserved_for: [COD]
species:
  - {name: A, units: g_COD/m3, default_concentration: 4.0, composition: {COD: 1.0, N: 0.1}}
  - {name: B, units: g_COD/m3, default_concentration: 1.0, composition: {COD: 1.0}}
  - {name: C, units: g_COD/m3, default_concentration: 1.0, composition: {COD: 2.0}}
conditions:
  - {name: T, units: K, default: 293.15}
  - {name: pH, default: 7.0}
parameters:
  k: {value: 0.1, units: 1/d, bounds: [0.01, 1.0], transform: positive_log, prior: {mean: 0.1, std: 0.02}, temperature: {theta: 1.07, ref_T: 293.15}}
  KS: {value: 1.0, units: g_COD/m3}
  Y: {value: 0.5, units: "-"}
expressions:
  e1: "k*[A]"
reactions:
  - name: r
    rate: "e1 * monod([A], KS)"
    stoichiometry: {A: -1, B: 1}
  - name: s
    rate: "kd*[B]"
    parameters: {kd: {value: 0.2, units: 1/d, temperature: {theta: 1.1, ref_T: 293.15}}}
    stoichiometry: {B: "-1/Y", C: auto}
""")
def d(body,extra=""): return "model: {name: d, extends: base.yaml"+extra+"}\n"+body
info=lambda m:(dc(m),dc(m,T=283.15),m.parameters,m.parameter_bounds,m.parameter_priors,np.asarray(m.default_parameters()))
show("plain",d(""),info)
show("value",d("parameters: {k: {value: 0.2}}"),info)
show("value out of bounds",d("parameters: {k: {value: 2}}"),info)
show("bare number",d("parameters: {k: 0.2}"),info)
show("new range prior on mean/std",d("parameters: {k: {prior: {range: [0.05,0.2]}}}"),info)
show("prior null",d("parameters: {k: {prior: null, value: 0.2}}"),info)
show("temp null",d("parameters: {k: {temperature: null}}"),info)
show("temp theta only",d("parameters: {k: {temperature: {theta: 1.0}}}"),info)
show("temp ref_T C",d("parameters: {k: {temperature: {ref_T: 20}}}"),info)
show("T to degC",d("conditions: [{name: T, units: degC, default: 20}]"),info)
show("param null",d("parameters: {k: null}"),info)
show("reaction param at top",d("parameters: {kd: {value: 0.4, units: 1/d}}"),info)
show("reaction local override",d("reactions: [{name: s, parameters: {kd: {value: 0.4}}}]"),info)
show("override rate",d("reactions: [{name: r, rate: 'k*[A]*2'}]"),info)
show("override expr",d("expressions: {e1: 'k*[A]*3'}"),info)
show("expr null",d("expressions: {e1: null}"),info)
show("remove str multi-char param",d("remove: {parameters: KS}\nreactions: [{name: r, rate: 'k'}]"),info)
show("remove str single-char species",d("remove: {species: C}"),info)
show("remove species list",d("remove: {species: [C]}"),info)
show("typo section",d("reaction: [{name: r}]"),info)
show("typo reaction name (new)",d("reactions: [{name: R, rate: 'k*[A]'}]"),info)
show("typo species",d("species: [{name: a, default_concentration: 3}]"),info)
show("species as dict",d("species: {A: {default_concentration: 3}}"),info)
show("reactions as dict",d("reactions: {r: {rate: 'k*[A]'}}"),info)
show("stoich change auto",d("reactions: [{name: s, stoichiometry: {C: 0.3}}]"),info)
show("change composition C",d("species: [{name: C, composition: {COD: 4.0}}]"),lambda m:(dc(m),m.composition()))
show("null composition",d("species: [{name: A, composition: null}]"),lambda m:(dc(m),m.composition()))
show("composition {}",d("species: [{name: A, composition: {}}]"),lambda m:(dc(m),m.composition()))
show("extends top+meta", "extends: base.yaml\n"+d(""))
show("extends typo","model: {name: d, extend: base.yaml}\n")
show("extends no ext","model: {name: d, extends: base}\n")
show("extends list","model: {name: d, extends: [base.yaml, asm1]}\n")
show("extends null","model: {name: d, extends: null}\n")
show("conditions default only",d("conditions: [{name: T, default: 283.15}]"),info)
show("species reorder",d("species: [{name: Z, units: g_COD/m3, composition: {COD: 1}}]\nreactions: [{name: r, stoichiometry: {Z: 1}}]"),lambda m:(m.species,dc(m),np.asarray(m.compute_stoich(m.default_parameters()))))
# multi level
w("mid.yaml",d("parameters: {k: {value: 0.2}}\nremove: {reactions: [s]}\nexpressions: {e1: 'k*[A]*3'}"))
show("two-level","model: {name: dd, extends: mid.yaml}\nparameters: {KS: {value: 4}}\nreactions: [{name: s, rate: 'k*[B]', stoichiometry: {B: -1}}]",info)
m,_=load(d("parameters: {k: {value: 0.2}}")); print(m.description, m.references, m.name); print(m.summary())
