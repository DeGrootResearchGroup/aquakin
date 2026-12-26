from lib import *
import yaml, glob
print("=== sets, independently read")
root="/home/user/aquakin/aquakin/models/parameter_sets/"
def rd(model,name):
    d=yaml.safe_load(open(f"{root}{model}/{name}.yaml")); t=d["temperature"]; t0=None if t=="not stated" else (t["value"]-(273.15 if t["units"]=="K" else 0))
    out={}
    if d.get("based_on"): out=rd(model,d["based_on"])
    for k,v in d["values"].items():
        v=v if isinstance(v,dict) else {"value":v}
        th=float(v["theta"]) if "theta" in v else math.exp(float(v["exp"])) if "exp" in v else None
        tt=v.get("temperature"); tv=t0 if tt is None else tt["value"]-(273.15 if tt["units"]=="K" else 0)
        if th is None and k in out: th=out[k][1]
        out[k]=(float(v["value"]),th,tv)
    return out
warnings.simplefilter("ignore")
bad=0;n=0
for f in sorted(glob.glob(root+"*/*.yaml")):
    mo,na=f.split("/")[-2],f.split("/")[-1][:-5]
    b=aquakin.load_model(mo); m=aquakin.load_model(mo,parameter_set=na); s=rd(mo,na)
    bt={b.parameters[i]:(math.exp(l),r) for i,l,r,_ in b.temperature_corrections}; mt={m.parameters[i]:(math.exp(l),r) for i,l,r,_ in m.temperature_corrections}
    off=273.15 if m.condition_units.get("T")=="K" else 0
    pb=np.asarray(b.default_parameters());p=np.asarray(m.default_parameters())
    for i,q in enumerate(m.parameters):
        n+=1
        if q not in s: ok=p[i]==pb[i] and mt.get(q)==bt.get(q); exp=None
        else:
            v,th,t0=s[q]; 
            if th is None and q not in bt: e=None
            else: e=(th if th is not None else bt[q][0],(t0+off) if t0 is not None else bt[q][1])
            got=mt.get(q); ok=p[i]==v and ((e is None and got is None) or (e and got and abs(e[0]-got[0])<1e-12 and abs(e[1]-got[1])<1e-9)); exp=(v,e)
        if not ok: bad+=1; print("DIFF",mo,na,q,p[i],mt.get(q),exp)
print("checked",n,"bad",bad)
print("=== gases molar mass")
G="""
model: {name: g}
species: [{name: SO, units: %s, default_concentration: 2.0}]
conditions: [{name: T, units: %s, default: %s}]
parameters: {k: {value: 1, units: 1/d}}
gases: {%s species: {SO: {gas: O2, molar_mass: %s}}}
reactions: [{name: r, rate: "k*[SO]", stoichiometry: {SO: -1}}]
"""
def gg(m): 
    g=m.gases; return [x for x in dir(g) if not x.startswith("_")], repr(g)[:600]
show("ok",G%("g_O2/m3","K",293.15,"",32000),gg)
show("mm 32",G%("g_O2/m3","K",293.15,"",32),lambda m:"loaded")
show("mm 32000 on mol/m3",G%("mol/m3","K",293.15,"",32000),lambda m:"loaded")
show("T degC omitted units",G%("g_O2/m3","degC",20,"",32000),lambda m:"loaded")
show("speciation twin mm 32 (compare)",(G%("g_N/m3","degC",20,"",32000)).replace("gases: { species: {SO: {gas: O2, molar_mass: 32000}}}","speciation: {field: pH, totals: {ammonia: {species: SO, molar_mass: 14}}}"),lambda m:"loaded")
