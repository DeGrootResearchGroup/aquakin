"""A study's parameters: and the shipped spec with each unit setting at its limits."""
src=open("fit.py").read(); exec(src[:src.index('C="clar.capture')])
import shutil,tempfile,yaml
from aquakin.study import run_study,check_study
C="clar.capture_efficiency"; d=tempfile.mkdtemp(dir="."); R=os.path.dirname(os.path.dirname(aquakin.__file__)); shutil.copytree(R+"/tests/fixtures/studies_0_6_0",d+"/p"); f=f"{d}/p/flowsheet.yaml"; y=yaml.safe_load(open(f))
y["units"]["clar"]=dict(kind="ideal_clarifier",model="decay",underflow_Q=2.,capture_efficiency=.9,particulate_species=[]) ; y["connections"].append("tank.out -> clar.inlet"); yaml.safe_dump(y,open(f,"w"),sort_keys=False)
def stu(v,kind,fn):
    p=f"{d}/p/studies/z{len(os.listdir(d+'/p/studies'))}"; os.makedirs(p); b={"simulate":{"kind":"simulate","streams":["clar.overflow"],"time":{"t_span":[0,1],"t_eval":[0,.5,1]},"parameters":{C:v}},"steady":{"kind":"simulate","streams":["clar.overflow"],"parameters":{C:v}},"rank":None}[kind]
    yaml.safe_dump({"study":b},open(p+"/study.yaml","w")); r=fn(p+"/study.yaml"); return str(r)[:60] if fn is check_study else "ran"
for kind in ("simulate","steady"):
    for v in (0,1,.95,1.25,-.1): t(f"study {kind} parameters capture {v}",lambda:stu(v,kind,run_study))
t("check_study capture 1.25",lambda:stu(1.25,"simulate",check_study))
shutil.rmtree(d)
