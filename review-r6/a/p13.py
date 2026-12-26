from lib import *
from aquakin.schema.loader import shipped_model_names, shipped_model_data
from aquakin.utils.yaml_text import dump_yaml
import re
rng=np.random.default_rng(3); warnings.simplefilter("ignore")
bad=[]
for n in shipped_model_names():
    m=aquakin.load_model(n); m2,_=load(dump_yaml(shipped_model_data(n)))
    C=np.asarray(m.default_concentrations())*rng.uniform(.5,2,m.n_species)
    a=m.dCdt(jnp.asarray(C),m.default_parameters(),m.default_conditions().fields,0); b=m2.dCdt(jnp.asarray(C),m2.default_parameters(),m2.default_conditions().fields,0)
    pm=m.petersen_matrix(); ok=np.array_equal(a,b) and m.parameters==m2.parameters and m.parameter_priors==m2.parameter_priors
    # petersen: written text evaluates to the coefficients
    env={p:float(v) for p,v in zip(m.parameters,m.default_parameters())}
    for i,r in enumerate(pm.reactions):
        for j,s in enumerate(pm.species):
            w_=pm.written[i][j]; v=0.0 if not w_ else (None if w_ in("auto","?") else eval(w_,{},{**env,**{k.split(".",1)[1]:x for k,x in env.items() if k.startswith(r+".")}}))
            if v is not None and abs(v-pm.coefficients[i,j])>1e-12*max(1,abs(v)): bad.append((n,r,s,w_,pm.coefficients[i,j]))
    # LaTeX evaluated?  summary equals
    ex=len(m.check_conservation()) if m.composition() else "no composition"
    print(n,ok,"viol",ex)
print("petersen mismatches",bad)
N="""
model: {name: n}
species: [{name: NO, units: g/m3, default_concentration: 1}, {name: ON, units: g/m3}, {name: Y, units: g/m3}, {name: N, units: g/m3}, {name: "SO4-2", units: g/m3},{name: Ca2+, units: g/m3}]
parameters: {k: {value: 1, units: 1/d}, y: {value: 2}}
reactions: [{name: 1st, rate: "k*[NO]", stoichiometry: {NO: -1, ON: y, Y: 1, N: 1, SO4-2: 1, Ca2+: 3}}]
"""
show("names",N,lambda m:(m.species,dc(m),m.reaction_names))
show("numeric name",N.replace("name: 1st","name: 1"),lambda m:m.reaction_names)
B="""
model: {name: n}
species: [{name: A, units: g/m3, default_concentration: 2}, {name: B, units: g/m3}]
parameters: {k: {value: 1, units: 1/d}%s}
expressions: {%s}
reactions: [{name: r, rate: "%s", %s stoichiometry: {A: -1}}]
"""
show("expr cycle",B%("","a: 'b', b: 'a'","a",""))
show("expr local param",B%("","a: 'kl*[A]'","a","parameters: {kl: {value: 3}},"))
show("expr named monod",B%("","monod: 'k*[A]'","monod",""))
show("expr precedence inlined",B%("","s: 'k+k'","s*[A]",""))
show("expr precedence power",B%("","s: '-k'","s**2*[A]",""))
show("expr number yaml",B%("","s: 3","s*[A]",""))
show("expr shadows param",B%("","k: '[A]'","k",""))
show("expr missing param unused",B%("","z: 'nope*[A]'","k*[A]",""))
show("param name with space",B%(", 'k 1': {value: 2}","","k*[A]",""))
show("param name with dash used",B%(", k-1: {value: 2}","","k-1",""),lambda m:(dc(m),m.parameters,m.summary()[-200:]))
show("param name digit first",B%(", 1k: {value: 2}","","1k*[A]",""))
show("param name T unreferenced",B%(", T: {value: 2}","","T*[A]",""))
show("rate number",B%("","","5",""))
show("rate yaml number",(B%("","","5","")).replace('"5"','5'))
show("reaction k local unused",B%("","","k*[A]","parameters: {kk: {value: 3}},"))
show("CRLF",(B%("","","k*[A]","")).replace("\n","\r\n")); show("BOM","\ufeff"+(B%("","","k*[A]","")).lstrip())
show("anchor merge","""
model: {name: n}
species: [{name: A, units: g/m3, default_concentration: 2}, {name: B, units: g/m3}]
parameters:
  k: &k {value: 1, units: 1/d, bounds: [0.1, 5]}
  j: {<<: *k, value: 3}
reactions: [{name: r, rate: "(k+j)*[A]", stoichiometry: {A: -1}}]
""")
