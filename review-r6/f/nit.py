import sys,warnings,re,pathlib,aquakin,numpy as np
D=pathlib.Path("tmp"); t=pathlib.Path("oldfix/asm1.yaml").read_text().replace("name: asm1","name: myasm",1)
(D/"own.yaml").write_text(t); 
import yaml
d=yaml.safe_load(t); comp={}
bare=yaml.safe_load(t)
for s in bare["species"]: s.pop("composition",None); s.pop("excluded_from_lab_cod",None); s["name"]=s["name"]
bare["parameters"]["zz"]={"value":1.0}
(D/"bare.yaml").write_text(yaml.safe_dump(bare,sort_keys=False))
def show(lab,f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: r=f()
        except Exception as e: r=repr(e)[:200]
    print(lab,r,[str(x.message)[:110] for x in w if "ile <" not in str(x.message)])
m=aquakin.load_model_from_file(D/"own.yaml")
show("declared cons",m.check_conservation); show("declared N",m.check_nitrogen)
b=aquakin.load_model_from_file(D/"bare.yaml"); c=aquakin.load_model("asm1").composition()
show("passed cons",lambda:b.check_conservation(composition=c)); show("passed N",lambda:b.check_nitrogen(composition=c))
from aquakin.plant import measures as M
