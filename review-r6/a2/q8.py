from q7 import P
from lib import *
import pathlib, shutil, yaml
from q1 import full
print("=======q8")
# latex
m,_=load('''
model: {name: l}
species: [{name: A, units: g/m3, default_concentration: 2.0}, {name: S_NO3-, units: g/m3}]
conditions: [{name: T, units: K, default: 293.15}, {name: pH, units: "-", default: 7.0}]
parameters: {a: {value: 2.0, units: 1/d, temperature: {theta: 1.07, ref_T: 283.15}}, b: {value: 3.0}, c: {value: 5.0}, k_max_1: {value: 1.0}}
reactions:
''' + "\n".join(f'  - {{name: r{i}, rate: "{e}", stoichiometry: {{A: -1}}}}' for i,e in enumerate(
 ["a-(b-c)","a/(b*c)","a/b/c","a/(b/c)","-(a+b)**2","a**b**c","(a**b)**c","(-a)**2","a*(b+c)","a*-b","(a/b)**c","a-(-b)","monod([A],b)**2","exp(-a*[A])**2","2*3**b","a-b+c","a-(b+c)","sqrt([A])/(b+c)","k_max_1*[S_NO3-]","safe_div(a,b)*c","arrhenius(a,b)","pH_switch(b)","monod_ratio([A],b,c)","1e-3*a","1.5e-10*a","log(a)/log(10)","(a*b)/(a+b)*c","-a**2","a/(-b)"])))
for i,(k,v) in enumerate(m.to_latex().items()): print(m.rates_written[k],"  =>  ",v)
# parameterised composition at overrides
t=full().replace("N: 0.086","N: iN").replace("conserved_for: [COD, N]","conserved_for: [COD]").replace("S_NH: auto","S_NH: '-iN'").replace("  KO:","  iN: {value: 86.0, units: g_N/kg_COD}\n  KO:")
P("comp expr",lambda: (lambda m: (m.composition()["X_H"], m.composition(params=m.parameter_values({"iN":50.}))["X_H"], m.compute_stoich(m.default_parameters())[0][2]))(load(t)[0]))
# flowsheet with changed model
d=pathlib.Path(D)/"proj"; (d/"models").mkdir(parents=True)
base='''
model: {{name: {n}{ext}}}
species: [{{name: A, units: g/m3, default_concentration: 4.0}}, {{name: B, units: g/m3}}]
conditions: [{{name: T, units: K, default: 293.15}}]
parameters: {{k: {{value: {k}, units: 1/{tu}}}}}
reactions: [{{name: r, rate: "k*[A]", stoichiometry: {{A: -1, B: 1}}}}]
'''
bf=d/"models"/"bb.yaml"; bf.write_text(base.format(n="bb",ext="",k=2.0,tu="d"))
vf=d/"models"/"vv.yaml"; vf.write_text("model: {name: vv, extends: bb.yaml}\nparameters: {k: {value: 3.0}}\n")
mv=aquakin.load_model_from_file(str(vf))
def mkp(m,k=None):
    p=aquakin.Plant("p",time_unit="d"); p.add_unit(aquakin.CSTRUnit("t",m,volume=100.,input_port_names=["in"],conditions={"T":293.15}))
    p.add_influent("f",m.influent({"A":4.},Q=100.,T=293.15),to="t.in"); return p
p=mkp(mv); p.to_spec(str(d/"flowsheet.yaml"))
ss=lambda p: np.asarray(p.steady_state().state)
P("orig A=4/(1+3)=1",lambda: ss(aquakin.Plant.from_spec(str(d/"flowsheet.yaml"))))
bf.write_text(base.format(n="bb",ext="",k=2.0,tu="h"))
P("base changed to per hour: 4/(1+72)=.0548",lambda: ss(aquakin.Plant.from_spec(str(d/"flowsheet.yaml"))))
P("old plant resave after base changed",lambda: p.to_spec(str(d/"flowsheet.yaml")))
P("old plant resave elsewhere",lambda: p.to_spec(str(d/"other.yaml")))
bf.write_text(base.format(n="bb",ext="",k=2.0,tu="d").replace("name: A, units: g/m3","name: A, units: kg/m3"))
P("base unit changed to kg/m3",lambda: ss(aquakin.Plant.from_spec(str(d/"flowsheet.yaml"))))
bf.write_text(base.format(n="bb",ext="",k=2.0,tu="d"))
s=yaml.safe_load((d/"flowsheet.yaml").read_text()); print(s["models"], s["units"]["f"] if "f" in s["units"] else s["units"])
s["models"]["vv"]["parameters"]={"k":7.0}; (d/"f2.yaml").write_text(yaml.safe_dump(s))
def g():
    p=aquakin.Plant.from_spec(str(d/"f2.yaml")); return ss(p), p.default_parameters(), np.asarray(p.steady_state(params=mv.parameter_values({"k":1.0})).state)
P("spec params k=7: .5; then k=1: 2",g)
P("resave keeps",lambda:(aquakin.Plant.from_spec(str(d/"f2.yaml")).to_spec(str(d/"f3.yaml")),yaml.safe_load((d/"f3.yaml").read_text())["models"]))
# edit value while flowsheet has own param: becomes edit
from aquakin.plant import model_edit as me
def ed():
    sp=yaml.safe_load((d/"f2.yaml").read_text())
    r=me.save_model_edits(sp,str(d/"f2.yaml"),model="vv",edits={"parameters":{"k":{"value":"11"}}}); 
    return r["warning"], ss(aquakin.Plant.from_spec(str(d/"f2.yaml"))), 4/12
P("edit",ed)
# model saved with changed name of param inside dataclasses.replace
