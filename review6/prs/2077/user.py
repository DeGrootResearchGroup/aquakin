"""Users' models: no phase, unreadable units, own composition, a renamed copy."""
import aquakin,tempfile,os
from aquakin.plant.kept_species import kept_species_changes as k
d=tempfile.mkdtemp()
def m(n,sp,ext=None):
    p=f"{d}/{n}.yaml"; t=f"model: {{name: {n}, version: '1', description: x}}\nspecies:\n"+"".join("  - {"+", ".join(f"{a}: {b}" for a,b in s.items())+"}\n" for s in sp)+"conditions: [{name: T, units: K, default: 293.15}]\nreactions:\n  - {name: r, rate: 'k*[SNO]', parameters: {k: {value: 1.0, units: d-1}}, stoichiometry: {SNO: -1}}\n"; open(p,"w").write(t); return aquakin.load_model_from_file(p)
def sp(n,u,**x): return dict(name=n,units=repr(u),default_concentration=0.,description=repr(x.pop("d",n)),**x)
A=m("a",[sp("SNO","mg/L as N"),sp("SALK","mg/L as CaCO3"),sp("X","g/m3"),sp("Y","mmol/L"),sp("Z","banana")]); B=m("b",[sp("SNO","g_N/m3"),sp("SALK","mol/m3"),sp("X","kg/m3"),sp("Y","mol/m3"),sp("Z","g/m3")])
print("own against own",[(c["name"],c["old"]["unit"],c["new"]["unit"]) for c in k(A,B)])
C=m("c",[sp("SNO","g_N/m3",d="'nitric oxide'")]); a=aquakin.load_model("asm1"); n=aquakin.load_model("asmn_n2o")
print("asm1 -> own SNO without a form",[c["name"] for c in k(a,C)],"asmn -> own",[c["name"] for c in k(n,C)])
for x in ("ozone_bromate","uv_h2o2","precipitation_metal_phosphate"): print(x,k(aquakin.load_model(x),A),k(A,aquakin.load_model(x)))
