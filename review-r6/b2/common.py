import shutil, traceback, numpy as np, yaml
from pathlib import Path
import aquakin
from aquakin.plant import CSTRUnit, InfluentSeries, Plant
B=Path("/tmp/claude-0/s/454775769116/scratchpad/b2")
FEED = dict(SI=30.0, SS=69.5, XI=51.2, XS=202.32, XB_H=28.17, SNH=31.56, SND=6.95, XND=10.59)
def project(name, t=None, Q=None, ss=None, V=1000.0, kla=None):
    f=B/"work"/name; shutil.rmtree(f,ignore_errors=True); (f/"models").mkdir(parents=True)
    (f/"models"/"asm1_local.yaml").write_text("model:\n  name: asm1_local\n  extends: asm1\n")
    m=aquakin.load_model_from_file(f/"models"/"asm1_local.yaml")
    p=Plant("tank")
    p.add_unit(CSTRUnit("tank", m, V, ["in"], conditions={"T":293.15}))
    if t is None: feed=InfluentSeries.constant(m,Q=2000.0,**FEED)
    else:
        c0=np.asarray(m.concentrations(FEED)); C=np.tile(c0,(len(t),1)); 
        if ss is not None: C[:,m.species_index["SNH"]]=ss
        feed=InfluentSeries(t=np.asarray(t,float),Q=np.asarray(Q,float),C=C,model=m)
    p.add_influent("feed",feed,to="tank.in"); p.register_stream("effluent","tank.out")
    p.to_spec(f/"flowsheet.yaml"); return f
def study(f,name,s):
    d=f/"studies"/name; shutil.rmtree(d,ignore_errors=True); d.mkdir(parents=True); (d/"study.yaml").write_text(yaml.safe_dump({"study":s})); return d
def probe(fn):
    print("=====",fn.__name__,flush=True)
    try: fn()
    except Exception as e: traceback.print_exc(limit=-4)
