exec(open("2077n/m.py").read())
import copy,tempfile,yaml
from aquakin.schema.loader import shipped_model_data,load_model_from_file
def mk(base,name,edit):
    d=copy.deepcopy(shipped_model_data(base)); d["model"]["name"]=name; edit({s["name"]:s for s in d["species"]},d); f=tempfile.mktemp(suffix=".yaml"); open(f,"w").write(yaml.safe_dump(d,sort_keys=False)); return load_model_from_file(f)
def pop(*names):
    def e(S,d):
        for n in names or S: S[n].pop("nitrogen_form",None)
    return e
def setf(**k):
    def e(S,d):
        for n,v in k.items(): S[n]["nitrogen_form"]=v
    return e
def extra(S,d): d["species"].append({"name":"SNO2x","units":"g_N/m3","description":"nitrite extra","default_concentration":0.,"phase":"soluble","composition":{"COD":-3.4286,"N":1.},"nitrogen_form":"oxidized"})
def nocomp(S,d):
    for s in d["species"]: s.pop("composition",None); s.pop("nitrogen_form",None)
def kg(S,d):
    pass
def held(p):
    c=p.units["nitrate_control"]; y=p.initial_state(); return f"holds {c.measured_species} reads {sorted(c.species_read('measured')) if c.measured_species else c}; setpoint {c.setpoint}; Qa {float(p.signals_at(0.,y)['bsm1_Qa']):.0f}"
def t(tag,m,**k): 
    def f():
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always"); x=m() if callable(m) else m; q=held(build(x,use_takacs=False,**k))
        return q+(f"  WARN {[str(w.message)[:260] for w in W][:2]}" if W else "")
    tr(tag,f)
t("asm1 + second oxidized",lambda:mk("asm1","u1",extra)); t("asmn_n2o + third oxidized",lambda:mk("asmn_n2o","u2",extra))
t("asmn_n2o, only nitrite declared oxidized",lambda:mk("asmn_n2o","u3",pop("SNO3")))
t("asmn_n2o, NO oxidized declared, SNO still gas",lambda:mk("asmn_n2o","u4",pop("SNO3","SNO2")))
t("asmn_n2o, no forms at all",lambda:mk("asmn_n2o","u5",pop()))
t("asmn_n2o, no composition",lambda:mk("asmn_n2o","u6",nocomp))
t("asm3 (SNOX), no forms",lambda:mk("asm3","u7",pop())); t("asm3, no composition",lambda:mk("asm3","u8",nocomp)); t("asm3, oxidized not declared, gas is",lambda:mk("asm3","u9",pop("SNOX")))
t("asm1 no forms",lambda:mk("asm1","u10",pop()))
n=aquakin.load_model("asmn_n2o"); a=aquakin.load_model("asm1")
for g in ("SNO","SN2O","SN2","SNH2OH","SNO3","SNO2","NOx","TN","TKN","SNH","nonsense","[SNO]","[SNO]+[SNO3]","SNO3+SNO2"): t(f"asmn_n2o nitrate_species={g!r}",n,nitrate_species=g)
for g in ("NOx","SNO"): t(f"asm1 {g}",a,nitrate_species=g)
t("adm-like: wats",lambda:aquakin.load_model("wats_sewer"))
kgm=lambda b,nm,keys:dataclasses.replace(aquakin.load_model(b),name=nm,species_units={**aquakin.load_model(b).species_units,**dict.fromkeys(keys,"kg_N/m3")})
import dataclasses
t("asm1, SNO in kg",lambda:kgm("asm1","k1",["SNO"])); t("asm1 SNO in kg, NOx",lambda:kgm("asm1","k1",["SNO"]),nitrate_species="NOx"); t("asmn, NO3+NO2 in kg",lambda:kgm("asmn_n2o","k2",["SNO3","SNO2"]))
for m in ("asmn_n2o","asm3_2step_n2o"):
    def f():
        x=aquakin.load_model(m); o=[]
        for s in ("ideal","benchmark"):
            p=build(x,sensors=s); y=yaml.safe_dump(p.to_spec()); q=Plant.from_spec(yaml.safe_load(y)); q.check(); i=p.initial_state(); o.append((s,np.array_equal(np.asarray(p.derivative(i)),np.asarray(q.derivative(q.initial_state()))),[k for k in p.parameters_named(p.default_parameters()) if "nitrate" in k] if hasattr(p,"parameters_named") else ""))
            if s=="benchmark": se=p.units["nitrate_sensor"]; o.append({k:v for k,v in vars(se).items() if k!="model" and not k.startswith("_")})
        return o
    tr("spec "+m,f)
