from lib import *
# limiter + remove etc; speciation input mistakes
S="""
model: {name: sp}
species:
  - {name: IC, units: mol/m3, default_concentration: 6.0}
  - {name: NH, units: mol/m3, default_concentration: 5.0}
  - {name: Na, units: mol/m3, default_concentration: 10.0}
  - {name: Cl, units: mol/m3, default_concentration: 4.0}
conditions: [{name: T, units: degC, default: 25}%s]
speciation:
  %s
  totals: {carbonate: {species: IC, molar_mass: 1000}, ammonia: {species: NH, molar_mass: 1000}%s}
  strong_anions: [{species: Cl, molar_mass: 1000, charge: %s}]
  strong_cations: [{species: Na, molar_mass: 1000, charge: %s}]
reactions: [{name: r, rate: "k*{pH}", parameters: {k: {value: 1, units: 1/d}}, stoichiometry: {IC: 1}}]
"""
f=lambda m:float(dc(m)[0])
show("ok",S%("","field: pH","",1,1),f)
show("dup NH as strong cation",(S%("","field: pH","",1,1)).replace("{species: Na, mol","{species: NH, molar_mass: 1000, charge: 1},{species: Na, mol"),f)
show("cation listed twice",(S%("","field: pH","",1,1)).replace("{species: Na, mol","{species: Na, molar_mass: 1000, charge: 1},{species: Na, mol"),f)
show("same species in anions and cations",(S%("","field: pH","",1,1)).replace("{species: Na, mol","{species: Cl, molar_mass: 1000, charge: 1},{species: Na, mol"),f)
show("two totals one species",S%("","field: pH",", acetate: {species: IC, molar_mass: 1000}",1,1),f)
show("neg charge",S%("","field: pH","",-1,1),f)
show("pH also declared",S%(",{name: pH, default: 7}","field: pH","",1,1),f)
show("field ph typo",S%("","field: ph","",1,1),f)
show("field T",S%("","field: T","",1,1),f)
show("temperature_units K",S%("","temperature_units: K","",1,1),f)
show("z in mol/m3?",S%("","z_cation_eq: 5","",1,1),f)
show("z cond",S%(",{name: z, default: 0.002}","z_cation_eq: {condition: z}","",1,1),f)
show("undeclared species",(S%("","field: pH","",1,1)).replace("species: Na","species: na"),f)
show("no strong ions key misspelt",(S%("","field: pH","",1,1)).replace("strong_anions","strong_anion"),f)
show("n_iter 10",S%("","n_iter: 10","",1,1),f)
show("molar mass default missing",(S%("","field: pH","",1,1)).replace("{species: NH, molar_mass: 1000}","{species: NH}"),f)
show("molar mass wrong",(S%("","field: pH","",1,1)).replace("{species: NH, molar_mass: 1000}","{species: NH, molar_mass: 14000}"),f)
# precipitation traps
Z="""
model: {name: col}
species: [{name: Ca, units: mol/m3, default_concentration: 3}, {name: IC, units: mol/m3, default_concentration: 5}, {name: X, units: mol/m3, default_concentration: %s}]
conditions: [{name: T, units: degC, default: 25}, {name: pH, default: 8.0}]
precipitation:
  %s
  minerals: [{name: cal, pKsp: %s, order: 2, solid: X, rate_constant: {value: 10, units: 1/d}, ions: [%s]}]
%s
"""
io="{species: Ca, molar_mass: 1000, count: 1, charge: 2},{species: IC, molar_mass: 1000, count: 1, charge: 2, fraction: carbonate}"
g=lambda m:(dc(m),float(m._augment_conditions(m.default_concentrations(),m.default_parameters(),m.default_conditions().fields,0)["SI_cal"][0]))
show("pok",Z%(1,"pH_field: pH",8.48,io,""),g)
show("negative pKsp",Z%(1,"pH_field: pH",-8.48,io,""),g)
show("Ksp instead of pKsp",Z%(1,"pH_field: pH","3.3e-9",io,""),g)
show("no solid seed",Z%(0,"pH_field: pH",8.48,io,""),g)
show("no fraction",Z%(1,"pH_field: pH",8.48,io.replace(", fraction: carbonate",""),""),g)
show("fraction bicarbonate",Z%(1,"pH_field: pH",8.48,io.replace("fraction: carbonate","fraction: bicarbonate"),""),g)
show("fraction ammonia on IC",Z%(1,"pH_field: pH",8.48,io.replace("fraction: carbonate","fraction: ammonia"),""),g)
show("ion molar default",Z%(1,"pH_field: pH",8.48,"{species: Ca, count: 1, charge: 2},{species: IC, count: 1, charge: 2, fraction: carbonate}",""),g)
show("charge -2",Z%(1,"pH_field: pH",8.48,io.replace("charge: 2, frac","charge: -2, frac"),""),g)
show("charge 0",Z%(1,"activity_model: davies",8.48,io.replace("charge: 2","charge: 0"),""),g)
show("count omitted",Z%(1,"pH_field: pH",8.48,"{species: Ca, molar_mass: 1000, charge: 2}",""),g)
show("rate const in 1/h",(Z%(1,"pH_field: pH",8.48,io,"")).replace("1/d","1/h"),lambda m:m.time_unit)
show("temperature-corrected rate const",(Z%(1,"pH_field: pH",8.48,io,"")).replace("units: 1/d","units: 1/d, temperature: {theta: 1.1, ref_T: 20}"),g)
show("mineral name twice in hand rate",Z%(1,"pH_field: pH",8.48,io,"reactions: [{name: x, rate: '{SI_cal}', stoichiometry: {X: 1}}]"),g)
show("solid also reagent ion",Z%(1,"pH_field: pH",8.48,io.replace("species: IC","species: X"),""),g)
